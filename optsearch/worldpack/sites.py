"""Site list: 2 per class.  `approx` is a search centre; the IPP is the nearest named OSM highway=trailhead node to
it (resolved by fetch.py and recorded in raw/osm/<site>/ipp.json and the manifest).  `alt` are same-class fallbacks."""

ROOT_RUNS = "~/.cache/drones-runs/2026-12/optsearch"

# ISRID hiker rings (Koester 2008 via SAREnv25; LIT_D §1.1) and linear-feature share (LIT_D §4)
RINGS = {
    "hiker_temperate_mountain": (1.1, 3.1, 5.8, 18.3),
    "hiker_temperate_flat": (0.6, 1.8, 3.2, 9.9),
    "hiker_dry_mountain": (1.6, 3.2, 6.5, 19.3),
    "hiker_dry_flat": (1.3, 2.1, 6.6, 13.1),
}
CLASS_PRIOR = {  # class -> (ring table, share of mass within 100 m of trail/road/drainage)
    "E1": ("hiker_temperate_mountain", 0.50),
    "E2": ("hiker_temperate_mountain", 0.50),
    "E5": ("hiker_temperate_mountain", 0.50),
    "E6": ("hiker_dry_mountain", 0.66),
    # E3 alpine (held-out only).  ISRID has no alpine row; G3_draft.md section 1 proposal (owner decision pending):
    # temperate-mountain rings with a 0.50 near-share.  Alternative for E3b: hiker_dry_mountain.
    "E3": ("hiker_temperate_mountain", 0.50),
}

SITES = [
    dict(id="E1a_smokies", cls="E1", region="Great Smoky Mountains NP, TN", approx=(35.6295, -83.4515)),
    dict(id="E1b_shenandoah", cls="E1", region="Shenandoah NP, VA (Old Rag)", approx=(38.5707, -78.2867)),
    dict(id="E2a_ncascades", cls="E2", region="North Cascades NP, WA (Cascade Pass)", approx=(48.4755, -121.0749)),
    dict(id="E2b_olympic", cls="E2", region="Olympic NP, WA (Sol Duc)", approx=(47.9540, -123.8350)),
    dict(id="E5a_newriver", cls="E5", region="New River Gorge NP, WV", approx=(38.0634, -81.0597)),
    dict(id="E5b_columbia", cls="E5", region="Columbia River Gorge NSA, OR", approx=(45.5762, -122.1158)),
    dict(id="E6a_superstition", cls="E6", region="Superstition Wilderness, AZ (Peralta)", approx=(33.3970, -111.3480)),
    dict(id="E6b_joshuatree", cls="E6", region="Joshua Tree NP, CA (Ryan Mountain)", approx=(33.9870, -116.1370)),
]
ALT = {
    "E1": dict(id="E1c_blueridge", cls="E1", region="Linville Gorge / Pisgah NF, NC", approx=(35.9500, -81.9300)),
    "E2": dict(id="E2c_rainier", cls="E2", region="Mount Rainier NP, WA (Carbon River)", approx=(46.9950, -121.9150)),
    "E5": dict(id="E5c_hellscanyon", cls="E5", region="Hells Canyon NRA", approx=(45.2400, -116.7000)),
    "E6": dict(id="E6c_organpipe", cls="E6", region="Organ Mountains NM", approx=(32.3300, -106.5600)),
}

# G3 confirmatory held-out sites (experiments/freeze/G3_draft.md section 1): >= 142 km from every dev site and from each
# other.  Built to worldpacks_heldout/ (SIM-5-heldout).  Never run policies on these before the G3 freeze.
HELDOUT = [
    dict(id="E1c_blueridge", cls="E1", region="Linville Gorge / Pisgah NF, NC", approx=(35.9500, -81.9300)),
    dict(id="E1d_whitemtns", cls="E1", region="White Mountain NF, NH (Lincoln Woods)", approx=(44.0640, -71.5880)),
    dict(id="E2c_rainier", cls="E2", region="Mount Rainier NP, WA (Carbon River)", approx=(46.9950, -121.9150)),
    dict(id="E2d_trinity", cls="E2", region="Trinity Alps Wilderness, CA (Canyon Creek)", approx=(40.8860, -123.0270)),
    dict(id="E5c_hellscanyon", cls="E5", region="Hells Canyon NRA, OR/ID", approx=(45.2400, -116.7000)),
    dict(id="E5d_redriver", cls="E5", region="Red River Gorge, KY", approx=(37.8300, -83.6600)),
    dict(id="E6c_organ", cls="E6", region="Organ Mountains, NM", approx=(32.3300, -106.5600)),
    dict(id="E3a_longspeak", cls="E3", region="Rocky Mountain NP, CO (Longs Peak)", approx=(40.2720, -105.5570)),
    dict(id="E3b_sierra", cls="E3", region="John Muir Wilderness, CA (Mosquito Flat)", approx=(37.4350, -118.7470)),
]

# Held-out set B (lead, 12-06 late): forest sites from the never-run G3b list (g3b_data/g3b_sites_frozen.json; same
# approx points), two per dev forest class, IPP >= 142 km from every dev and set-A IPP and from each other. E2h/E2k/E5i/E5j
# packs were built by G3b with the same worldpack code; E1h/E1m (never built by G3b) are built here (W18).
HELDOUT_B = [
    dict(id="E1h_adirondack", cls="E1", region="Adirondack High Peaks, NY (Adirondak Loj)", approx=(44.183, -73.964)),
    dict(id="E1m_allegheny", cls="E1", region="Allegheny NF, PA (Hearts Content)", approx=(41.692, -79.258)),
    dict(id="E2h_threesisters", cls="E2", region="Three Sisters Wilderness, OR (Green Lakes)", approx=(44.029, -121.736)),
    dict(id="E2k_sawtooth", cls="E2", region="Sawtooth NRA, ID (Redfish Lake)", approx=(44.144, -114.916)),
    dict(id="E5i_bigsouthfork", cls="E5", region="Big South Fork NRRA, KY (Blue Heron)", approx=(36.67, -84.548)),
    dict(id="E5j_rogue", cls="E5", region="Rogue River, OR (Grave Creek)", approx=(42.646, -123.589)),
]
