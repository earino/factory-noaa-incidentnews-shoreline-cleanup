import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from source_io import fetch

SOURCE_URL = 'https://incidentnews.noaa.gov/raw/incidents.csv'
ID_COL = 'id'
TIME_COL = 'open_date'
TARGET_COL = 'is_measure_shore'
SOURCE_TARGET_COL = 'measure_shore'
FEATURE_COLS = ['commodity', 'max_ptl_release_gallons', 'lat', 'lon', 'state', 'month']
OUTPUT_COLS = [ID_COL, TIME_COL] + FEATURE_COLS + [TARGET_COL]

_START = pd.Timestamp('1990-01-01')
_TRAIN_END = pd.Timestamp('2013-01-01')
_EVAL_END = pd.Timestamp('2019-01-01')
_HOLDOUT_END = pd.Timestamp('2026-01-01')

_STATE_NAMES = {
    'alabama': 'AL',
    'alaska': 'AK',
    'arizona': 'AZ',
    'arkansas': 'AR',
    'california': 'CA',
    'colorado': 'CO',
    'connecticut': 'CT',
    'delaware': 'DE',
    'florida': 'FL',
    'georgia': 'GA',
    'hawaii': 'HI',
    'idaho': 'ID',
    'illinois': 'IL',
    'indiana': 'IN',
    'iowa': 'IA',
    'kansas': 'KS',
    'kentucky': 'KY',
    'louisiana': 'LA',
    'maine': 'ME',
    'maryland': 'MD',
    'massachusetts': 'MA',
    'michigan': 'MI',
    'minnesota': 'MN',
    'mississippi': 'MS',
    'missouri': 'MO',
    'montana': 'MT',
    'nebraska': 'NE',
    'nevada': 'NV',
    'new hampshire': 'NH',
    'new jersey': 'NJ',
    'new mexico': 'NM',
    'new york': 'NY',
    'north carolina': 'NC',
    'north dakota': 'ND',
    'ohio': 'OH',
    'oklahoma': 'OK',
    'oregon': 'OR',
    'pennsylvania': 'PA',
    'rhode island': 'RI',
    'south carolina': 'SC',
    'south dakota': 'SD',
    'tennessee': 'TN',
    'texas': 'TX',
    'utah': 'UT',
    'vermont': 'VT',
    'virginia': 'VA',
    'washington': 'WA',
    'west virginia': 'WV',
    'wisconsin': 'WI',
    'wyoming': 'WY',
    'district of columbia': 'DC',
    'puerto rico': 'PR',
    'virgin islands': 'VI',
    'guam': 'GU',
    'american samoa': 'AS',
    'northern mariana islands': 'MP',
}
_STATE_ABBRS = set(_STATE_NAMES.values())


def _norm_text(value):
    if value is None:
        return ''
    try:
        if pd.isna(value):
            return ''
    except (TypeError, ValueError):
        pass
    return str(value).replace(chr(11), ' ').strip()


def _alpha_tokens(text):
    tokens = []
    current = []
    for char in text:
        if char.isalpha():
            current.append(char)
        else:
            if current:
                tokens.append(''.join(current))
                current = []
    if current:
        tokens.append(''.join(current))
    return tokens


def _parse_state(location):
    text = _norm_text(location)
    if not text:
        return 'unknown'
    segments = [segment.strip() for segment in text.split(',') if segment.strip()]
    for segment in reversed(segments):
        low = segment.casefold()
        if low in _STATE_NAMES:
            return _STATE_NAMES[low]
        if len(segment) == 2 and segment.isupper() and segment in _STATE_ABBRS:
            return segment
    tokens = _alpha_tokens(text)
    low_tokens = [token.casefold() for token in tokens]
    for name, code in sorted(_STATE_NAMES.items(), key=lambda item: (-len(item[0]), item[0])):
        parts = name.split()
        count = len(parts)
        for index in range(len(low_tokens) - count + 1):
            if low_tokens[index:index + count] == parts:
                return code
    return 'unknown'


def _to_number(value):
    text = _norm_text(value).replace(',', '')
    if not text:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _parse_bool(value):
    text = _norm_text(value).casefold()
    if text in {'1', '1.0', 'true', 't', 'yes', 'y'}:
        return 1
    if text in {'0', '0.0', 'false', 'f', 'no', 'n'}:
        return 0
    return np.nan


def _coarse_commodity(value):
    text = _norm_text(value).casefold()
    if not text or text in {'unknown', 'not available', 'n/a', 'na', 'none', 'not reported', 'unidentified'}:
        return 'other/unknown'
    if 'bunker' in text or 'heavy fuel' in text or 'residual' in text or 'no. 6' in text or 'no 6' in text:
        return 'heavy fuel/bunker'
    if 'fuel oil' in text:
        return 'heavy fuel/bunker'
    if 'diesel' in text or 'gasoline' in text or 'petrol' in text:
        return 'diesel/gasoline'
    if 'hydraulic' in text or 'lubric' in text or 'motor oil' in text or 'gear oil' in text:
        return 'lubricating/hydraulic oil'
    if 'crude' in text:
        return 'crude oil'
    return 'other/unknown'


def _read_csv(path):
    last_error = None
    for encoding in ('utf-8-sig', 'utf-8', 'latin-1'):
        for engine in ('c', 'python'):
            try:
                frame = pd.read_csv(
                    path,
                    dtype=str,
                    keep_default_na=False,
                    na_values=[],
                    encoding=encoding,
                    engine=engine,
                )
                frame.columns = [str(column).strip() for column in frame.columns]
                return frame
            except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
                last_error = exc
    raise AssertionError('Could not read the downloaded CSV; the last reader error was ' + str(last_error))


def _record(checks, name, observed, expected, passed, failure_message=None):
    checks.append({
        'check': name,
        'observed': str(observed)[:2000],
        'expected': str(expected)[:2000],
        'passed': bool(passed),
    })
    if not passed:
        message = failure_message if failure_message is not None else name + ' failed. Observed: ' + str(observed) + '. Expected: ' + str(expected)
        raise AssertionError(str(message)[:4000])


def _field_failure(observed_headers, missing, member):
    message = (
        'Source field check failed. Observed headers: '
        + str(observed_headers)
        + '. Missing required names: '
        + str(missing)
        + '. Selected archive member: '
        + str(member)
        + '. Source URL: '
        + SOURCE_URL
    )
    return message[:4000]


def build(output: Path, cache: Path):
    output = Path(output)
    cache = Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    checks = []

    source_path = Path(fetch(SOURCE_URL, cache, 'incidents.csv'))
    if not source_path.exists():
        raise AssertionError('Downloaded source file is missing at ' + str(source_path))
    payload = source_path.read_bytes()
    _record(
        checks,
        'Source download',
        'file ' + source_path.name + '; size bytes ' + str(len(payload)) + '; sha256 ' + hashlib.sha256(payload).hexdigest(),
        'A nonempty CSV downloaded from the published NOAA IncidentNews raw URL',
        len(payload) > 0,
    )

    frame = _read_csv(source_path)
    observed_headers = list(frame.columns)
    required_source_columns = [ID_COL, TIME_COL, SOURCE_TARGET_COL, 'threat', 'commodity', 'max_ptl_release_gallons', 'lat', 'lon', 'location']
    missing_columns = [name for name in required_source_columns if name not in frame.columns]
    _record(
        checks,
        'Required source fields',
        'observed headers ' + str(observed_headers),
        'required names present ' + str(required_source_columns),
        len(missing_columns) == 0,
        _field_failure(observed_headers, missing_columns, source_path.name),
    )
    _record(checks, 'Source rows', 'rows read ' + str(len(frame)), 'nonzero row count', len(frame) > 0)

    ids = frame[ID_COL].map(_norm_text)
    threat = frame['threat'].map(_norm_text)
    open_date_raw = frame[TIME_COL].map(_norm_text)
    target_raw = frame[SOURCE_TARGET_COL].map(_norm_text)
    volume_raw = frame['max_ptl_release_gallons'].map(_norm_text)
    location = frame['location'].map(_norm_text)
    target = target_raw.map(_parse_bool)
    commodity = frame['commodity'].map(_coarse_commodity)
    volume = volume_raw.map(_to_number)
    lat = frame['lat'].map(_to_number)
    lon = frame['lon'].map(_to_number)
    state = location.map(_parse_state)
    dates = pd.to_datetime(open_date_raw, errors='coerce').dt.normalize()
    month = dates.dt.month

    threat_oil = threat.str.casefold().eq('oil')
    oil_count = int(threat_oil.sum())
    threat_counts = threat.value_counts(dropna=False).head(15).to_dict()
    _record(
        checks,
        'Threat values present',
        'Oil row count ' + str(oil_count) + '; other row count ' + str(len(frame) - oil_count) + '; most common threat values ' + str(threat_counts),
        'Oil threat incidents exist; other threat values may exist in the file and are excluded by the frozen population',
        oil_count > 0,
    )

    valid_date_count = int(dates.notna().sum())
    _record(
        checks,
        'Notification date parsing',
        'parseable open_date count ' + str(valid_date_count) + '; unparseable or blank count ' + str(len(frame) - valid_date_count),
        'open_date values parse as calendar dates; unparseable rows are excluded from the population rather than labeled',
        valid_date_count > 0,
    )

    raw_target_counts = target_raw[threat_oil & dates.notna()].value_counts(dropna=False).head(15).to_dict()
    true_count = int(target.eq(1).sum())
    false_count = int(target.eq(0).sum())
    unknown_target_count = int(target.isna().sum())
    blank_target_count = int(target_raw.eq('').sum())
    _record(
        checks,
        'Response target encoding',
        'definitive true count ' + str(true_count) + '; definitive false count ' + str(false_count) + '; unrecognized or blank count ' + str(unknown_target_count) + '; blank count ' + str(blank_target_count) + '; raw values among dated Oil rows ' + str(raw_target_counts),
        'the publisher column measure_shore carries definitive booleans; unrecognized and blank responses are excluded and never treated as negative labels',
        true_count > 0 and false_count > 0,
    )

    lat_valid = lat.notna() & lat.between(-90, 90)
    lon_valid = lon.notna() & lon.between(-180, 180)
    coord_ok = lat_valid | lon_valid
    lat_out = lat.notna() & ~lat_valid
    lon_out = lon.notna() & ~lon_valid
    _record(
        checks,
        'Coordinate parsing',
        'parseable lat count ' + str(int(lat.notna().sum())) + '; parseable lon count ' + str(int(lon.notna().sum())) + '; rows with at least one valid coordinate ' + str(int(coord_ok.sum())) + '; out-of-range lat count ' + str(int(lat_out.sum())) + '; out-of-range lon count ' + str(int(lon_out.sum())),
        'At least some rows carry valid coordinates; out-of-range coordinates are treated as missing and never as zero',
        int(coord_ok.sum()) > 0,
    )

    example_mask = ids.eq('10692')
    if bool(example_mask.any()):
        example_threat = threat[example_mask].iloc[0]
        example_date_value = dates[example_mask].iloc[0]
        example_date_text = example_date_value.strftime('%Y-%m-%d') if pd.notna(example_date_value) else 'missing'
        example_raw = target_raw[example_mask].iloc[0]
        example_ok = example_threat.casefold() == 'oil' and pd.notna(example_date_value)
        example_observed = 'incident 10692 found; threat ' + example_threat + '; open_date ' + example_date_text + '; raw measure_shore value ' + example_raw
    else:
        example_ok = False
        example_observed = 'incident 10692 not found in the downloaded CSV'
    _record(
        checks,
        'Publisher source example incident 10692',
        example_observed,
        'Incident 10692 is present with Oil primary threat and a parseable open_date consistent with the publisher page dated 2023-11-16',
        example_ok,
    )

    remaining = threat_oil.copy()
    pre_1990 = remaining & dates.notna() & (dates < _START)
    remaining = remaining & ~pre_1990
    from_2026 = remaining & dates.notna() & (dates >= _HOLDOUT_END)
    remaining = remaining & ~from_2026
    bad_date = remaining & dates.isna()
    remaining = remaining & ~bad_date
    no_coord = remaining & ~coord_ok
    remaining = remaining & ~no_coord
    no_label = remaining & target.isna()
    remaining = remaining & ~no_label
    blank_id = remaining & ids.eq('')
    remaining = remaining & ~blank_id
    population_mask = remaining
    population_count = int(population_mask.sum())
    excluded_total = int(pre_1990.sum()) + int(from_2026.sum()) + int(bad_date.sum()) + int(no_coord.sum()) + int(no_label.sum()) + int(blank_id.sum())
    _record(
        checks,
        'Population size',
        'included rows ' + str(population_count)
        + '; Oil rows ' + str(oil_count)
        + '; excluded pre-1990 ' + str(int(pre_1990.sum()))
        + '; excluded 2026 or later ' + str(int(from_2026.sum()))
        + '; excluded unparseable date ' + str(int(bad_date.sum()))
        + '; excluded without valid coordinate ' + str(int(no_coord.sum()))
        + '; excluded without definitive label ' + str(int(no_label.sum()))
        + '; excluded blank id ' + str(int(blank_id.sum())),
        'A nonempty population of Oil incidents from 1990-01-01 through 2025-12-31 with at least one valid coordinate, a definitive measure_shore boolean, and a nonempty id; the recorded exclusion categories account for every Oil row',
        population_count > 0 and population_count + excluded_total == oil_count,
    )

    included_dates = dates[population_mask]
    outside_count = int(((included_dates < _START) | (included_dates >= _HOLDOUT_END)).sum())
    _record(
        checks,
        'Included notification dates',
        'minimum ' + str(included_dates.min()) + '; maximum ' + str(included_dates.max()) + '; outside window count ' + str(outside_count),
        'All included open_date values lie in the half-open range from 1990-01-01 through 2026-01-01',
        outside_count == 0,
    )

    included_ids = ids[population_mask]
    blank_id_count = int(included_ids.eq('').sum())
    unique_id_count = int(included_ids.nunique())
    duplicate_ids = included_ids[included_ids.duplicated()].unique().tolist()
    duplicate_examples = duplicate_ids[:20]
    id_ok = blank_id_count == 0 and unique_id_count == len(included_ids)
    id_failure = 'Incident identifier check failed. Row count ' + str(len(included_ids)) + '; unique id count ' + str(unique_id_count) + '; blank id count ' + str(blank_id_count) + '; duplicate examples ' + str(duplicate_examples) + '. Expected one row per incident id from the column id.'
    _record(
        checks,
        'Incident identifier stability',
        'row count ' + str(len(included_ids)) + '; unique id count ' + str(unique_id_count) + '; blank id count ' + str(blank_id_count) + '; duplicate examples ' + str(duplicate_examples),
        'Every included row has a nonempty id value and appears exactly once',
        id_ok,
        id_failure,
    )

    included_target = target[population_mask]
    positive_count = int((included_target == 1).sum())
    negative_count = int((included_target == 0).sum())
    _record(
        checks,
        'Included target classes',
        'positive count ' + str(positive_count) + '; negative count ' + str(negative_count),
        'Both target classes 1 and 0 are present in the included population',
        positive_count > 0 and negative_count > 0,
    )

    included_volume = volume[population_mask]
    included_volume_raw = volume_raw[population_mask]
    nonmissing_volume_count = int(included_volume.notna().sum())
    blank_volume_count = int(included_volume_raw.eq('').sum())
    unparsed_volume = included_volume_raw[included_volume.isna() & ~included_volume_raw.eq('')]
    unparsed_volume_examples = unparsed_volume.value_counts().head(10).to_dict()
    volume_array = included_volume.to_numpy(dtype='float64')
    present_mask = included_volume.notna().to_numpy()
    nonfinite_volume_count = int(np.sum(~np.isfinite(volume_array) & present_mask))
    negative_volume_count = int(np.sum((volume_array < 0) & present_mask))
    _record(
        checks,
        'Potential release volume',
        'nonmissing included count ' + str(nonmissing_volume_count)
        + '; blank included count ' + str(blank_volume_count)
        + '; unparsed nonblank count ' + str(int(len(unparsed_volume)))
        + '; unparsed examples ' + str(unparsed_volume_examples)
        + '; negative count ' + str(negative_volume_count)
        + '; nonfinite count ' + str(nonfinite_volume_count),
        'max_ptl_release_gallons is a plain numeric gallon quantity when present; blank and non-numeric values remain missing and are never zero, and no negative or non-finite gallon value appears',
        negative_volume_count == 0 and nonfinite_volume_count == 0,
    )

    included_lat = lat[population_mask]
    included_lon = lon[population_mask]
    both_coord_count = int((included_lat.notna() & included_lon.notna()).sum())
    one_coord_count = int((included_lat.notna() ^ included_lon.notna()).sum())
    neither_coord_count = len(included_lat) - both_coord_count - one_coord_count
    _record(
        checks,
        'Included coordinate coverage',
        'both coordinates count ' + str(both_coord_count) + '; exactly one coordinate count ' + str(one_coord_count) + '; neither coordinate count ' + str(neither_coord_count),
        'Every included row has at least one in-range coordinate, matching the frozen population rule',
        neither_coord_count == 0,
    )

    included_commodity = commodity[population_mask]
    commodity_counts = included_commodity.value_counts().to_dict()
    allowed_commodity = {'crude oil', 'diesel/gasoline', 'heavy fuel/bunker', 'lubricating/hydraulic oil', 'other/unknown'}
    bad_commodity = sorted(set(included_commodity.unique()) - allowed_commodity)
    _record(
        checks,
        'Commodity coarse classes',
        'value counts ' + str(commodity_counts),
        'values drawn only from crude oil, diesel/gasoline, heavy fuel/bunker, lubricating/hydraulic oil and other/unknown',
        len(bad_commodity) == 0,
    )

    included_month = month[population_mask]
    month_values = sorted(int(value) for value in included_month.dropna().unique())
    _record(
        checks,
        'Calendar month derivation',
        'distinct month values ' + str(month_values),
        'month is an integer from 1 through 12 derived from open_date',
        bool(included_month.between(1, 12).all()),
    )

    included_state = state[population_mask]
    state_counts = included_state.value_counts().head(20).to_dict()
    allowed_states = set(_STATE_ABBRS) | {'unknown'}
    bad_state = sorted(set(included_state.unique()) - allowed_states)
    unknown_state_count = int(included_state.eq('unknown').sum())
    _record(
        checks,
        'State derivation',
        'shipped state counts ' + str(state_counts) + '; unknown count ' + str(unknown_state_count),
        'state is either a two-letter USPS code parsed from the location text or the literal unknown when no state was recognized',
        len(bad_state) == 0,
    )

    filtered = frame.loc[population_mask].copy()
    filtered['_id'] = ids[population_mask]
    filtered['_date'] = dates[population_mask]
    filtered['_target'] = target[population_mask].astype(int)
    filtered['_commodity'] = commodity[population_mask].astype(str)
    filtered['_volume_log'] = np.log1p(included_volume)
    filtered['_lat'] = included_lat.where(lat_valid[population_mask])
    filtered['_lon'] = included_lon.where(lon_valid[population_mask])
    filtered['_state'] = state[population_mask].astype(str)
    filtered['_month'] = month[population_mask].astype(int)

    all_rows = filtered.sort_values(['_date', '_id'], kind='mergesort').reset_index(drop=True)

    split = pd.Series(index=all_rows.index, dtype='object')
    split[(all_rows['_date'] >= _START) & (all_rows['_date'] < _TRAIN_END)] = 'train'
    split[(all_rows['_date'] >= _TRAIN_END) & (all_rows['_date'] < _EVAL_END)] = 'eval'
    split[(all_rows['_date'] >= _EVAL_END) & (all_rows['_date'] < _HOLDOUT_END)] = 'holdout'

    split_summary = {}
    for name in ('train', 'eval', 'holdout'):
        subset = all_rows.loc[split.eq(name)]
        split_summary[name] = {
            'rows': int(len(subset)),
            'positives': int((subset['_target'] == 1).sum()),
            'negatives': int((subset['_target'] == 0).sum()),
        }
    _record(
        checks,
        'Date split assignment',
        'summary ' + str(split_summary) + '; unassigned count ' + str(int(split.isna().sum())),
        'Every included row is assigned to exactly one half-open window: train 1990-01-01 through 2013-01-01, eval 2013-01-01 through 2019-01-01, holdout 2019-01-01 through 2026-01-01, with nonempty class rows in each split',
        bool(split.notna().all())
        and all(split_summary[name]['rows'] > 0 for name in ('train', 'eval', 'holdout'))
        and all(split_summary[name]['positives'] > 0 and split_summary[name]['negatives'] > 0 for name in ('train', 'eval', 'holdout')),
    )

    window_checks = []
    for name, window_start, window_end in (
        ('train', _START, _TRAIN_END),
        ('eval', _TRAIN_END, _EVAL_END),
        ('holdout', _EVAL_END, _HOLDOUT_END),
    ):
        subset = all_rows.loc[split.eq(name)]
        if len(subset) == 0:
            window_checks.append((name, 0, 'empty', 'empty', False))
        else:
            min_date = subset['_date'].min().strftime('%Y-%m-%d')
            max_date = subset['_date'].max().strftime('%Y-%m-%d')
            inside = bool(((subset['_date'] >= window_start) & (subset['_date'] < window_end)).all())
            window_checks.append((name, len(subset), min_date, max_date, inside))
    _record(
        checks,
        'Split window membership',
        'window summaries ' + str(window_checks),
        'Each split contains only rows inside its own half-open date window',
        all(item[4] for item in window_checks),
    )

    out = pd.DataFrame({
        ID_COL: all_rows['_id'].astype(str),
        TIME_COL: all_rows['_date'].dt.strftime('%Y-%m-%d'),
        'commodity': all_rows['_commodity'].astype(str),
        'max_ptl_release_gallons': all_rows['_volume_log'],
        'lat': all_rows['_lat'],
        'lon': all_rows['_lon'],
        'state': all_rows['_state'].astype(str),
        'month': all_rows['_month'].astype(int),
        TARGET_COL: all_rows['_target'].astype(int),
    })
    out = out[OUTPUT_COLS]
    output_columns = list(out.columns)
    _record(
        checks,
        'Output column contract',
        'columns ' + str(output_columns),
        'columns exactly ' + str(OUTPUT_COLS),
        output_columns == OUTPUT_COLS,
    )

    forbidden = [name for name in output_columns if name.startswith('is_measure_') and name != TARGET_COL]
    forbidden += [name for name in output_columns if name.startswith('measure_')]
    extra_forbidden = [name for name in ('description', 'posts', 'name', 'location', 'tags', 'threat') if name in output_columns]
    _record(
        checks,
        'Post-hoc response and narrative fields excluded',
        'response measure columns ' + str(forbidden) + '; narrative or location columns ' + str(extra_forbidden) + '; output columns ' + str(output_columns),
        'Only the shipped target column is_measure_shore is present; every other response measure column plus description, posts, name, tags and location text are excluded from the outputs',
        len(forbidden) == 0 and len(extra_forbidden) == 0,
    )

    missing_volume = int(out['max_ptl_release_gallons'].isna().sum())
    missing_lat = int(out['lat'].isna().sum())
    missing_lon = int(out['lon'].isna().sum())
    unknown_commodity = int(out['commodity'].eq('other/unknown').sum())
    unknown_state = int(out['state'].eq('unknown').sum())
    expected_missing_volume = int(all_rows['_volume_log'].isna().sum())
    expected_missing_lat = int(all_rows['_lat'].isna().sum())
    expected_missing_lon = int(all_rows['_lon'].isna().sum())
    expected_unknown_commodity = int(all_rows['_commodity'].eq('other/unknown').sum())
    expected_unknown_state = int(all_rows['_state'].eq('unknown').sum())
    _record(
        checks,
        'Feature missingness preserved',
        'missing max_ptl_release_gallons count ' + str(missing_volume)
        + '; missing lat count ' + str(missing_lat)
        + '; missing lon count ' + str(missing_lon)
        + '; other or unknown commodity count ' + str(unknown_commodity)
        + '; unknown state count ' + str(unknown_state),
        'Missing numeric feature values stay empty and are never imputed as zero; missing commodity text and unrecognized state text use the declared unknown category; counts match the constructed rows',
        missing_volume == expected_missing_volume
        and missing_lat == expected_missing_lat
        and missing_lon == expected_missing_lon
        and unknown_commodity == expected_unknown_commodity
        and unknown_state == expected_unknown_state,
    )

    split_paths = {
        'train': output / 'public' / 'train.csv',
        'eval': output / 'public' / 'eval.csv',
        'holdout': output / 'private' / 'holdout.csv',
    }
    for split_name in ('train', 'eval', 'holdout'):
        subset = out.loc[split.eq(split_name)].copy()
        subset.to_csv(
            split_paths[split_name],
            index=False,
            na_rep='',
            lineterminator=chr(10),
            float_format='%.10g',
        )
        written = pd.read_csv(split_paths[split_name], dtype=str, keep_default_na=False, na_values=[])
        _record(
            checks,
            'Written split file for ' + split_name,
            'header ' + str(list(written.columns)) + '; rows ' + str(len(written)),
            'header exactly ' + str(OUTPUT_COLS) + ' with row count ' + str(int(split.eq(split_name).sum())),
            list(written.columns) == OUTPUT_COLS and len(written) == int(split.eq(split_name).sum()),
        )

    return checks
