"""Which probe a site was recorded with: site_config ``probe`` <- project EPHYS ``PROBE``.

Set ``probe`` in site_config.yaml when a site used a different probe from the rest
of the project (e.g. after a re-implant)::

    probe: H10

The value is a key of PROBE_FILES, a probe file name, or a path to a probe file.
Files are looked up in Kilosort's probe folder first, then in the repo's probes/.
"""
import os

PROBE_FILES = {
    "P1": "cambridge_P1.prb",          # 4 shank
    "H10": "cambridge_H10.prb",        # 2 shank
    "H13": "cambridge_H13.json",       # 1 shank, linear
    "H15": "cambridge_H15.json",       # 2 shank
    "M16": "microprobes_16ch.prb",     # microprobes with 16 wires
}

REPO_PROBE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "probes"))


def get_probe_name(site_config=None, project_config=None, default="H10"):
    """The site's probe: site ``probe`` <- project EPHYS PROBE (or older PROBETYPE) <- default."""
    site_probe = (site_config or {}).get("probe")
    if site_probe:
        return str(site_probe)
    ephys = (project_config or {}).get("EPHYS") or {}
    return str(ephys.get("PROBE") or ephys.get("PROBETYPE") or default)


def find_probe_file(name, probe_dirs=()):
    """Path of the probe file for a PROBE_FILES key, a file name, or a path."""
    known = {k.upper(): v for k, v in PROBE_FILES.items()}
    filename = known.get(name.upper(), name)
    candidates = [os.path.join(d, filename) for d in list(probe_dirs) + [REPO_PROBE_DIR]]
    if os.path.dirname(filename):
        candidates.insert(0, filename)
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise ValueError("Probe %r not found. Use one of %s, or a probe file name or path. Looked for: %s"
                     % (name, sorted(PROBE_FILES), candidates))


def load_site_probe(site_config=None, project_config=None, default="H10"):
    """Load the site's probe with Kilosort. Returns (probe dict, name, file path)."""
    import kilosort
    name = get_probe_name(site_config, project_config, default)
    path = find_probe_file(name, [str(kilosort.PROBE_DIR)])
    print("Using probe %s (%s)%s" % (name, path, " from site_config" if (site_config or {}).get("probe") else ""))
    return kilosort.io.load_probe(path), name, path


def check_recorded_channels(site_config, channel_ids):
    """Raise if site_config ``recorded_channels`` is not exactly what the recording contains.

    channel_ids : amplifier channel names in the recording, in file order ('A-015', ...). Sites
    without ``recorded_channels`` are not checked here (the sort compares the probe with the binary).
    """
    recorded = (site_config or {}).get('recorded_channels')
    if not recorded:
        return
    found = [int(str(c).split('-')[-1]) for c in channel_ids]
    expected = sorted(int(c) for c in recorded)
    if found != expected:
        raise ValueError(
            "site_config recorded_channels does not match the recording (%d listed, %d recorded). "
            "Listed but not recorded: %s. Recorded but not listed: %s."
            % (len(expected), len(found), sorted(set(expected) - set(found)), sorted(set(found) - set(expected))))


def site_channels(prb, site_config=None):
    """Probe restricted to the channels in the site's ephys binary. Returns (probe, intan_channels).

    A probe file's ``chanMap`` holds Intan amplifier channel numbers (A-xxx). The binary has one
    column per recorded channel, in Intan order, without the site's ``bad_channels``; when only some
    channels were enabled in Intan, they are listed in site_config ``recorded_channels`` (create-site
    fills it in from settings.xml)::

        recorded_channels: [15, 16, 75, 76]

    The returned probe has only the sites that are in the binary, with ``chanMap`` giving each
    site's column and ``n_chan`` their count; ``intan_channels`` are their Intan numbers.
    """
    import numpy as np
    site_config = site_config or {}
    chan = np.asarray(prb['chanMap']).ravel()
    keep = np.ones(len(chan), bool)
    recorded = site_config.get('recorded_channels')
    if recorded:
        missing = sorted(set(int(c) for c in recorded) - set(int(c) for c in chan))
        if missing:
            raise ValueError("recorded_channels %s are not in the probe's chanMap" % missing)
        keep &= np.isin(chan, list(recorded))
    bad = site_config.get('bad_channels') or []
    if bad:
        keep &= ~np.isin(chan, list(bad))
    out = dict(prb)
    for key in ('kcoords', 'xc', 'yc'):
        out[key] = np.asarray(prb[key])[keep]
    intan = chan[keep]
    # column in the binary = rank of the Intan channel number among the channels kept
    out['chanMap'] = np.unique(intan, return_inverse=True)[1]
    out['n_chan'] = int(keep.sum())
    return out, intan
