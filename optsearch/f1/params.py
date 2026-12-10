"""F1 constants. Each value carries its source or is marked *prov.* (provisional assumption). The whole dataclass is
hashed into experiments/SIM-F1-bench/params_manifest.json at S6 (plan section 5.5); later changes are post hoc."""
from dataclasses import dataclass, asdict, field
import hashlib, json, math


@dataclass(frozen=True)
class F1Params:
    # ---- geometry ----
    block_m: float = 250.0              # evidence block (4 x 4 per F0 1 km region)
    sub_per_region: int = 4
    base_sub: int = 4                   # drone-base map: 4 x 4 sub-cells per block (62.5 m)
    box_margin_km: float = 0.3          # CHM/DTM box = area extent + margin
    # ---- altitude bands (height above DTM; plan 2.3) ----
    alt_low_min_m: float = 60.0
    canopy_clear_m: float = 15.0        # low band >= p95 canopy + clearance
    alt_high_m: float = 120.0           # Part 107 cap
    # ---- radios (plan 2.2a) ----
    f_mesh_ghz: float = 2.4
    mapl_mesh_db: float = 115.0         # F0 value
    f_hw_ghz: float = 0.915             # study-06 radios: 915 MHz, 20 dBm, 230 kbps (REVAMP_BRIEF.md:139)
    mapl_hw_db: float = 127.0           # *prov.* 125-130 until antenna gains / sensitivity are known (Q5)
    sigma_db: float = 6.0               # *prov.*; sweep {3, 6, 9}
    sigma_e_db: float = 2.0             # endpoint (per block, per episode) part; *prov.*, fitted at S6 to field independence
    link_theta_min: float = 2.0         # F0 AR(1) correlation time
    k_earth: float = 4.0 / 3.0
    profile_step_m: float = 50.0
    # ---- foliage (plan 2.2a): levels F-low / F-nom / F-W ----
    am_low_949_db: float = 26.5         # STRESS_DESIGN A_m at 949 MHz, scaled by f^0.75 (review 1.1)
    am_a1: float = 0.18                 # ITU-R P.833 A_m = A1 f_MHz^alpha
    am_alpha: float = 0.752
    gamma_915: float = 0.25             # dB/m *prov.*
    gamma_2400: float = 0.5             # dB/m *prov.*
    weiss_cap_m: float = 400.0
    link_model: str = "itm"              # D0096: ITM (Longley-Rice) engine on the F1 surface; "bull" = P.526 Bullington
    foliage_nominal: str = "W"         # S6 (SIM-F1-bench B5): FIELD_LINKDEP's 451 m edge at 915 MHz is matched by
                                        # Weissberger (370-523 m at MAPL 125-130); P.833 nom/low give 1.4-3 km -> optimistic end
    base_ant_m: float = 3.0
    pole_above_canopy_m: float = 5.0
    stand_edge_chm_m: float = 5.0       # CHM above this = stand
    # ---- detection (plan 2.3) ----
    hfov_deg: float = 50.0              # thermal 640 px, *prov.*
    vfov_deg: float = 40.0
    width_px: int = 640
    target_m: float = 1.7               # prone person, longest dimension
    subj_h_m: float = 0.5
    fps: float = 4.0                    # *prov.*
    t_int_s: float = 0.010              # bolometer integration/time constant *prov.*
    pd_slope: float = 1.08              # logit pd per doubling of px (F4 recall by pixel height)
    pd_open: float = 0.61               # FIELD_ROC open-terrain pd_frame (B5 round-1 data)
    pd_open_range_m: float = 60.0       # field geometry: target at 35-90 m -> anchor range
    lad_kappa: float = 0.25             # crown extinction G*LAD per m *prov.* (swept)
    crown_base_frac: float = 0.35       # crown occupies (frac*h, h]
    n_subj_samples: int = 16            # latent visibility samples per block
    conf_view_offnadir_deg: float = 10.0   # confirm look: hover near nadir over the fix *prov.*
    # ---- speeds / energy (plan 2.4) ----
    v_cruise: float = 15.0              # m/s (F0 0.9 km/min)
    v_slow: float = 7.0                 # m/s, search speed option
    mass_kg: float = 2.0
    endurance_cruise_min: float = 40.0  # F0's assumption carried over (NOT an external anchor)
    rotor_r_m: float = 0.12
    n_rotor: int = 4
    fm: float = 0.6                     # figure of merit (induced power efficiency) *prov.*
    cd_area_m2: float = 0.03            # equivalent flat-plate drag area *prov.*
    profile_frac: float = 0.15          # blade-profile power as fraction of hover induced *prov.*
    u_tip: float = 120.0                # Zeng 2019 form
    eta_climb: float = 0.7
    rho_air: float = 1.225
    # ---- motion (plan 2.5; mix weights are ASSUMPTIONS until B3) ----
    strat_mix: tuple = (0.25, 0.25, 0.15, 0.15, 0.10, 0.10)   # RW, route, direction, drainage, view, stay *prov.*
    slope_barrier_deg: float = 45.0
    veg_factor_tree: float = 0.7
    veg_factor_shrub: float = 0.85
    mc_agents: int = 20000
    kernel_bucket_min: int = 30
    # ---- side channel ----
    iridium_mask_deg: float = 8.2
    sbd_base: float = 0.95              # F0

    def manifest(self):
        d = asdict(self)
        return dict(params=d, sha256=hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest())

    def am_db(self, level, f_ghz):
        """Maximum terminal-in-woodland excess loss A_m (dB) for foliage level 'low' | 'nom'."""
        fm = f_ghz * 1000.0
        if level == "low":
            return self.am_low_949_db * (fm / 949.0) ** 0.75
        return self.am_a1 * fm ** self.am_alpha

    def gamma(self, f_ghz):
        return self.gamma_915 if f_ghz < 1.5 else self.gamma_2400


P1 = F1Params()
FOLIAGE_LEVELS = ("low", "nom", "W")
