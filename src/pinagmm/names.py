"""Output names, units, periods and the recommended input range of PINAGMM."""

G = 980.665  # cm/s2 per g

COMPONENTS = ("M", "I", "V")  # major, intermediate and vertical principal components
COMPONENT_NAMES = {"M": "Major", "I": "Intermediate", "V": "Vertical"}

PERIODS = (0.03, 0.05, 0.08, 0.1, 0.16, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)

# Fault mechanism codes (NGA-West2). Normal and normal-oblique faulting are not covered by the model.
MECHANISMS = {0: "Strike-slip", 2: "Reverse", 3: "Reverse-oblique"}

# Recommended input range (outside it the predictions are not validated)
DOMAIN = {"Mw": (4.5, 7.6), "Rrup": (10.0, 200.0), "Vs30": (180.0, 760.0), "Ztor": (0.0, 15.0)}

# Internal model names -> public names (per component)
_INTERNAL = {"q_energy": "E", "q_duration": "D", "q_centroid": "C", "q_spread": "S",
             "wl_value": "fL", "wu_value": "fU", "PGV": "PGV", "Sa_0": "PGA"}
UNITS = {"E": "g2*s", "D": "s", "C": "s", "S": "s", "fL": "Hz", "fU": "Hz",
         "PGA": "g", "PGV": "cm/s", "SA": "g"}
PARAMS = ("E", "D", "C", "S", "fL", "fU")
IMS = ("PGA", "PGV") + tuple(f"SA_{T:g}" for T in PERIODS)
OUTPUTS = [f"{c}_{q}" for c in COMPONENTS for q in IMS + PARAMS]  # order of the 69 outputs


def public_name(internal: str) -> str:
    """'M_Sa_1' -> 'M_SA_1', 'M_q_energy' -> 'M_E', 'M_Sa_0' -> 'M_PGA'."""
    comp, key = internal.split("_", 1)
    if key in _INTERNAL:
        return f"{comp}_{_INTERNAL[key]}"
    return f"{comp}_SA_{float(key.split('_')[1]):g}"


def quantity(name: str) -> str:
    """'M_SA_1' -> 'SA', 'I_PGV' -> 'PGV', 'V_fL' -> 'fL'."""
    return name.split("_")[1]


def unit(name: str) -> str:
    return UNITS[quantity(name)]


def is_im(name: str) -> bool:
    """True for PGA, PGV and SA outputs (the quantities that can be used as conditioning targets)."""
    return quantity(name) in ("PGA", "PGV", "SA")
