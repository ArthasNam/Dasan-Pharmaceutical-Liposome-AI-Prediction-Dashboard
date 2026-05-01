// OnCue Solid Support Liposome Platform — Lecithin Profiles
// PC is the primary phospholipid in food-grade lecithin (~60-70%)
// PE, PS, PI are minor constituents shown for reference (disabled in demo)

export const LIPID_PROFILES = {
  "PC": {
    // Approximated from natural soy PC dominant species (C16:0/C18:1)
    chainLength1: 16,
    unsaturation1: 0,
    chainLength2: 18,
    unsaturation2: 1,
    fractionCSP3: 0.9048,
    fr_unbrch_alkane: 21,
    defaultChol: 0,
    defaultSteric: 0,
    defaultSSA: 50,             // Specific Surface Area Index (1-100)
    defaultLSRatio: 28,          // % (Lecithin / Support mass ratio)
    modelKey: "POPC"             // Internal lookup key for lipid_stats
  }
};

// Lipids displayed in the selector UI
export const LIPID_NAMES_ACTIVE = ["PC"];
export const LIPID_NAMES_DISABLED = ["PE", "PS", "PI"];

// ── Dissolution kinetics parameters (Noyes-Whitney derived) ──
// Used to compute effective hydration parameter from physical inputs
export const DISSOLUTION_PARAMS = {
  ssaRange: [1, 100],             // Specific Surface Area Index (1=Small, 100=Large)
  lsRatioRange: [5, 40],          // %
  outputRange: [0.4, 1.0],        // Shifted min to 0.4 to make <150nm hard to reach
  weights: { surfaceArea: 0.35, lsRatio: 0.65 } // Increased L/S ratio influence
};
