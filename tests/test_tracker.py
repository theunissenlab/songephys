import os
import shutil
import time

import pytest
from click.testing import CliRunner

from songephys import tracker as trk
from songephys.cli import cli


def _write(p, data=b'x'):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(data)


def _age(p, seconds):
    t = time.time() - seconds
    os.utime(p, (t, t))


@pytest.fixture
def world(tmp_path):
    """E:-like drive with raw + analysis trees, a NAS folder, and a tracker.yaml."""
    drive, nas = tmp_path / 'drive', tmp_path / 'nas'
    raw, ana = drive / 'Ephys', drive / 'Analysis'
    # Intan session (single file per stream) with an Audio subfolder
    s1 = raw / 'AIV' / 'Bird1' / 'Bird1__261104_080442'
    _write(str(s1 / 'info.rhd'))
    _write(str(s1 / 'amplifier.dat'), b'a' * 100)
    _write(str(s1 / 'Audio' / 'x.wav'), b'w' * 10)
    # a second Intan session, not yet processed
    _write(str(raw / 'AIV' / 'Bird1' / 'Bird1__261107_075352' / 'info.rhd'))
    # SpikeGLX run with two sessions in one bird config
    for run in ('261203_Bird2_social_g0', '261207_Bird2_social_g0'):
        r = raw / 'RA' / 'Bird2' / 'spikeglx_data' / run
        _write(str(r / f'{run}_t0.nidq.meta'))
        _write(str(r / f'{run}_imec0' / f'{run}_t0.imec0.ap.bin'), b'b' * 50)
    # FeedbackPlease audio day
    _write(str(drive / 'Audio' / 'FeedbackPlease' / 'Bird3-M' / '20261023' / 'Bird3-M_20261023_155405_session_settings.ini'))
    _write(str(drive / 'Audio' / 'FeedbackPlease' / 'Bird3-M' / '20261023' / 'a.wav'))
    # bird-level settings file above the day folders is not a recording
    _write(str(drive / 'Audio' / 'FeedbackPlease' / 'Bird3-M' / 'Bird3-m_session_settings.ini'))

    # Intan site: sorted + curated, with an NWB
    site = ana / 'AIV' / 'Bird1' / 'sites' / 'Bird1_site01_261104_080442'
    _write(str(site / 'site_config.yaml'),
           b'download_type: local\nfilelist:\n- Bird1__261104_080442/settings.xml\n- Bird1__261104_080442/info.rhd\n')
    _write(str(site / 'ks4_261104' / 'spike_times.npy'))
    _age(str(site / 'ks4_261104' / 'spike_times.npy'), 3600)
    _write(str(site / 'ks4_261104' / 'cluster_group.tsv'))
    _write(str(site / 'Bird1_site01_261104_080442.nwb'), b'n' * 20)
    _age(str(site / 'Bird1_site01_261104_080442.nwb'), 3600)
    # Neuropixels site: bird config with two sessions; only the first is sorted (uncurated) with an NWB
    npx = ana / 'RA' / 'Bird2' / 'sites' / 'Bird2_npx'
    _write(str(npx / 'site_config.yaml'), (
        f"bird: Bird2\nraw_dir: {raw / 'RA' / 'Bird2' / 'spikeglx_data'}\nnwb_dir: {npx}\n"
        "sessions:\n  261203_Bird2_social:\n    gate: '0'\n  261207_Bird2_social:\n    gate: '0'\n").encode())
    ks = npx / 'catgt_261203_Bird2_social_g0' / '261203_Bird2_social_g0_imec0' / 'imec0_ks4'
    _write(str(ks / 'spike_times.npy'))
    _write(str(ks / 'cluster_group.tsv'))   # written by KS at sort time: not curated
    _write(str(npx / '261203_Bird2_social.nwb'))
    _age(str(npx / '261203_Bird2_social.nwb'), 3600)

    nas.mkdir()
    tracker = tmp_path / 'trk' / 'tracker.yaml'
    trk.write_template(tracker, [raw, drive / 'Audio'], [ana], nas=None)
    text = tracker.read_text().replace("  {}   # e.g.", f"  '{drive}': '{nas}'  # e.g.")
    tracker.write_text(text)
    return dict(drive=drive, nas=nas, raw=raw, ana=ana, tracker=str(tracker), s1=s1, site=site)


def _by_id(recs):
    return {r.id: r for r in recs}


def test_parse_date():
    assert trk.parse_date('Turq48m__261104_080442') == '2026-11-04'
    assert trk.parse_date('261203_Kiwi62f_social_Rose75m_17t_g0') == '2026-12-03'
    assert trk.parse_date('20261023') == '2026-10-23'
    assert trk.parse_date('Turq48m') is None


def test_mirror_maps_both_ways(tmp_path):
    m = trk.Mirror({str(tmp_path / 'drive'): str(tmp_path / 'nas'),
                    str(tmp_path / 'drive' / 'Ephys'): str(tmp_path / 'other')})
    assert m.nas_path(tmp_path / 'drive' / 'Audio' / 'A') == str(tmp_path / 'nas' / 'Audio' / 'A')
    # longest prefix wins
    assert m.nas_path(tmp_path / 'drive' / 'Ephys' / 'X') == str(tmp_path / 'other' / 'X')
    assert m.local_path(tmp_path / 'nas' / 'Audio' / 'A') == str(tmp_path / 'drive' / 'Audio' / 'A')
    assert m.nas_path(tmp_path / 'elsewhere') is None


def test_scan_finds_recordings_and_stages(world):
    recs, sites, state = trk.scan(world['tracker'], check_units=False)
    r = _by_id(recs)
    assert set(r) == {'Bird1__261104_080442', 'Bird1__261107_075352', '261203_Bird2_social_g0',
                      '261207_Bird2_social_g0', 'Bird3-M/20261023'}
    a = r['Bird1__261104_080442']
    assert a.kind == 'intan' and a.date == '2026-11-04' and a.group.endswith('AIV/Bird1')
    assert a.n_files == 3   # Audio/ subfolder belongs to the session
    assert a.status['raw'] == 'ok' and a.status['backup'] == 'no'
    assert a.status['site'] == a.status['sorted'] == a.status['curated'] == a.status['nwb'] == 'ok'
    assert a.next == 'backup'

    assert r['Bird1__261107_075352'].status['site'] == 'no'
    # each npx run only gets its own sort / NWB
    g1, g2 = r['261203_Bird2_social_g0'], r['261207_Bird2_social_g0']
    assert g1.status['sorted'] == 'ok' and g1.status['curated'] == 'no' and g1.status['nwb'] == 'ok'
    assert g2.status['site'] == 'ok' and g2.status['sorted'] == 'no' and g2.status['nwb'] == 'no'
    # audio day: processing stages don't apply
    fp = r['Bird3-M/20261023']
    assert fp.kind == 'feedbackplease' and fp.status['sorted'] == 'n/a' and fp.next == 'backup'

    assert os.path.exists(trk.csv_path(world['tracker']))
    assert state['recordings']['Bird1__261104_080442']['done']['sorted'] == trk._today()


def test_backup_partial_complete_and_nas_only(world):
    s1, nas = world['s1'], world['nas']
    dst = nas / os.path.relpath(s1, world['drive'])
    _write(str(dst / 'info.rhd'))
    _write(str(dst / 'amplifier.dat'), b'a' * 99)   # truncated copy
    r = _by_id(trk.scan(world['tracker'], check_units=False)[0])['Bird1__261104_080442']
    assert r.status['backup'] == 'part' and 'differ in size' in r.detail['backup'] and 'missing' in r.detail['backup']

    shutil.rmtree(dst)
    shutil.copytree(s1, dst)
    r = _by_id(trk.scan(world['tracker'], check_units=False)[0])['Bird1__261104_080442']
    assert r.status['backup'] == 'ok'

    # free the local copy: still listed, now only on the NAS, processing status intact
    shutil.rmtree(s1)
    r = _by_id(trk.scan(world['tracker'], check_units=False)[0])['Bird1__261104_080442']
    assert r.status['raw'] == 'nas' and r.status['backup'] == 'ok' and r.status['sorted'] == 'ok'
    assert r.n_files == 3

    # gone from both: flagged
    shutil.rmtree(dst)
    r = _by_id(trk.scan(world['tracker'], check_units=False)[0])['Bird1__261104_080442']
    assert r.status['raw'] == 'MISSING'


def test_removed_root_is_forgotten_not_missing(world):
    trk.scan(world['tracker'], check_units=False)
    text = open(world['tracker']).read()
    audio = [l for l in text.splitlines() if l.strip().startswith('- ') and 'Audio' in l][0]
    open(world['tracker'], 'w').write(text.replace(audio + '\n', ''))
    recs, _, state = trk.scan(world['tracker'], check_units=False)
    assert 'Bird3-M/20261023' not in _by_id(recs)
    assert 'Bird3-M/20261023' not in state['recordings']
    assert 'Bird1__261104_080442' in _by_id(recs)


def test_untracked_kind_is_forgotten(world):
    trk.scan(world['tracker'], check_units=False)
    text = open(world['tracker']).read().replace(
        'kinds: [intan, spikeglx, feedbackplease]', 'kinds: [intan, spikeglx]')
    open(world['tracker'], 'w').write(text)
    recs, _, state = trk.scan(world['tracker'], check_units=False)
    assert {r.kind for r in recs} == {'intan', 'spikeglx'}
    assert not any(s['kind'] == 'feedbackplease' for s in state['recordings'].values())


def test_id_change_does_not_leave_a_ghost(world):
    # a second folder with the same name makes ids path-based; removing it makes them short again
    dup = world['drive'] / 'Ephys' / 'Other' / 'Bird1__261107_075352'
    _write(str(dup / 'info.rhd'))
    ids = set(_by_id(trk.scan(world['tracker'], check_units=False)[0]))
    assert 'Bird1__261107_075352' not in ids
    shutil.rmtree(dup)
    recs, _, state = trk.scan(world['tracker'], check_units=False)
    live = [r for r in recs if r.name == 'Bird1__261107_075352' and r.local]
    assert [r.id for r in live] == ['Bird1__261107_075352'] and live[0].status['raw'] == 'ok'
    # one state entry for the surviving folder (the deleted duplicate is reported MISSING)
    paths = [s['path'] for k, s in state['recordings'].items() if s['name'] == 'Bird1__261107_075352']
    assert sorted(paths) == sorted([live[0].path, str(dup)])
    gone = [r for r in recs if r.name == 'Bird1__261107_075352' and not r.local]
    assert [r.status['raw'] for r in gone] == ['MISSING']


def test_nas_offline_is_unknown(world):
    shutil.rmtree(world['nas'])
    r = _by_id(trk.scan(world['tracker'], check_units=False)[0])['Bird1__261104_080442']
    assert r.status['backup'] == '?' and 'offline' in r.detail['backup']


def test_curated_after_phy_save(world):
    _write(str(world['site'] / 'ks4_261104' / 'cluster_info.tsv'))
    ks = world['ana'] / 'RA' / 'Bird2' / 'sites' / 'Bird2_npx' / 'catgt_261203_Bird2_social_g0' / '261203_Bird2_social_g0_imec0' / 'imec0_ks4'
    _write(str(ks / 'cluster_info.tsv'))
    r = _by_id(trk.scan(world['tracker'], check_units=False)[0])
    assert r['261203_Bird2_social_g0'].status['curated'] == 'ok'


def test_nwb_units_check(world):
    h5py = pytest.importorskip('h5py')
    p = str(world['site'] / 'Bird1_site01_261104_080442.nwb')
    with h5py.File(p, 'w') as f:
        f.create_dataset('units/id', data=[0, 1, 2])
    _age(p, 3600)
    r = _by_id(trk.scan(world['tracker'])[0])['Bird1__261104_080442']
    assert r.status['units'] == 'ok'
    with h5py.File(p, 'w') as f:
        f.create_group('acquisition')
    _age(p, 3600)
    r = _by_id(trk.scan(world['tracker'])[0])['Bird1__261104_080442']
    assert r.status['units'] == 'no'
    # just written: don't open it
    os.utime(p, None)
    r = _by_id(trk.scan(world['tracker'])[0])['Bird1__261104_080442']
    assert r.status['units'] == '?'


def test_overrides_skip_ignore_notes(world):
    text = open(world['tracker']).read().replace(
        'datasets: {}',
        "datasets:\n  Bird1__261107_*:\n    skip: [site, sorted, curated, nwb, units, nwb_backup]\n"
        "    notes: no ephys\n  '*Bird2_social_g0':\n    ignore: true\n")
    open(world['tracker'], 'w').write(text)
    recs = trk.scan(world['tracker'], check_units=False)[0]
    r = _by_id(recs)
    assert '261203_Bird2_social_g0' not in r
    b = r['Bird1__261107_075352']
    assert b.notes == 'no ephys' and b.status['sorted'] == 'n/a' and b.next == 'backup'


def test_cli_scan_status_show_backup(world):
    run = CliRunner()
    env = {'SONGEPHYS_TRACKER': world['tracker']}
    res = run.invoke(cli, ['datasets', 'scan', '--no-units'], env=env)
    assert res.exit_code == 0, res.output
    assert 'Bird1__261104_080442' in res.output and 'need backup' in res.output

    res = run.invoke(cli, ['datasets', 'status', '-g', 'Bird2', '-n', 'sorted'], env=env)
    assert res.exit_code == 0, res.output
    assert '261207_Bird2_social_g0' in res.output and '261203_Bird2_social_g0' not in res.output

    res = run.invoke(cli, ['datasets', 'show', 'Bird1__261104*'], env=env)
    assert res.exit_code == 0, res.output
    assert 'ks4_261104' in res.output and 'Bird1_site01_261104_080442.nwb' in res.output

    res = run.invoke(cli, ['datasets', 'backup', 'Bird1__261104_080442', '--dry-run'], env=env)
    assert res.exit_code == 0, res.output
    assert ('robocopy' if os.name == 'nt' else 'rsync') in res.output
    assert not os.listdir(world['nas'])


def test_backup_copies_and_verify(world):
    if os.name == 'nt' and not shutil.which('robocopy'):
        pytest.skip('robocopy not available')
    if os.name != 'nt' and not shutil.which('rsync'):
        pytest.skip('rsync not available')
    run = CliRunner()
    env = {'SONGEPHYS_TRACKER': world['tracker']}
    run.invoke(cli, ['datasets', 'scan', '--no-units'], env=env)
    res = run.invoke(cli, ['datasets', 'backup', 'Bird1__261104_080442', '-y'], env=env)
    assert res.exit_code == 0, res.output
    r = _by_id(trk.scan(world['tracker'], check_units=False)[0])['Bird1__261104_080442']
    assert r.status['backup'] == 'ok'

    res = run.invoke(cli, ['datasets', 'verify', 'Bird1__261104_080442'], env=env)
    assert res.exit_code == 0 and 'identical' in res.output
    dst = world['nas'] / os.path.relpath(world['s1'], world['drive'])
    _write(str(dst / 'amplifier.dat'), b'Z' * 100)   # same size, different content
    res = run.invoke(cli, ['datasets', 'verify', 'Bird1__261104_080442'], env=env)
    assert res.exit_code != 0 and 'content differs' in res.output
    assert trk.load_state(world['tracker'])['recordings']['Bird1__261104_080442']['verified']['ok'] is False
