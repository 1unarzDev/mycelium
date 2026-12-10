"""WorldPack builder (worldpack-v0): real-geodata site tiles, ISRID prior, terrain link model, F0 region graph.

Modules: sites (site list), fetch (raw downloads: Copernicus DEM, ESA WorldCover, OSM Overpass), build (rasters,
prior, region graph, npz + manifest), linkmodel (FSPL + Deygout P.526 + Weissberger + shadowing), bench (B1/B5 checks,
figures).  Raw downloads live under ~/.cache/drones-runs/2026-12/optsearch/raw/ and are treated as untrusted data.
"""
SIM_RELEASE = "worldpack-v0"
