/**
 * Decoupled electrochemical chemistry presets.
 * Currently active: PEMFC Cathode ORR (O2 + 4H+ + 4e- -> 2H2O),
 * strictly matching Li Xing / Ye Shengjie theses & CUDA solvers.
 * Schema is pre-structured for smooth migration to CO2RR GDE (CO2 -> CO/C2H4).
 */

export const CONSTANTS = Object.freeze({
  R: 8.314,
  F: 96485,
});

export const CHEMISTRY_PRESETS = Object.freeze({
  pemfc_orr: {
    id: 'pemfc_orr',
    name: 'PEMFC 阴极氧还原 (ORR)',
    shortName: 'PEMFC · O₂',
    equation: 'O₂ + 4H⁺ + 4e⁻ → 2H₂O',
    reactantName: 'O₂',
    reactantLabel: '氧气浓度 c(O₂)',
    reactantUnit: 'mol/m³',
    molarMass: 32.0, // g/mol (used identically to mass_transfer.cu Knudsen formula)
    electrons: 4,
    alphaC: 0.5,
    alphaA: 0.5,
    bulkDiffusivity: 2.84e-5, // m^2/s in gas pore (mass_transfer.cu L357)
    // Henry's constant H/RT and interfacial mass-transfer coefficient k_is (mass_transfer.cu L31, L36)
    Hi: 1.5,
    kis: 1.0e-2,
    // Butler-Volmer kinetic constants (mass_transfer.cu L23-26)
    i0: 1.5e-3, // A/m^2 exchange current density
    cRef: 40.0, // mol/m^3 reference concentration
    sigmaCarbon: 5000.0, // S/m electronic conductivity k1 (mass_transfer.cu L29)
    defaults: {
      T: 348.0, // K (75 °C)
      RH: 0.9, // Relative humidity 0.2 - 1.0
      cIn: 7.354, // mol/m^3 inlet O2 concentration (mass_transfer.cu L28)
      etaApp: 0.34, // V applied cathodic overpotential
      inletVelocity: 0.08, // lattice velocity in flow channel (D3Q19)
      gdlPorosity: 0.72,
      mplPorosity: 0.48,
      clPorosity: 0.40,
      ptc: 0.60, // Pt/C mass ratio
      ic: 0.45, // Ionomer/Carbon mass ratio
      seed: 42,
    },
    /**
     * Water uptake lambda(RH) & ionomer diffusivity / proton conductivity
     * Directly from mass_transfer.cu L369-370 & L870-871.
     */
    waterUptake(RH) {
      const rh = Math.max(0.15, Math.min(1.0, RH));
      return 0.043 + 17.18 * rh - 39.85 * rh * rh + 36.0 * rh * rh * rh;
    },
    ionomerDiffusivity(RH) {
      const lam = this.waterUptake(RH);
      return 1.14698e-10 * Math.pow(Math.max(0.05, lam), 0.708);
    },
    protonConductivity(RH, T) {
      const lam = this.waterUptake(RH);
      const base = Math.max(0.05, 0.5139 * lam - 0.326);
      return base * Math.exp(1268.0 * (1.0 / 303.15 - 1.0 / T));
    },
  },

  // Pre-wired architectural template for future CO2RR migration
  co2rr_gde: {
    id: 'co2rr_gde',
    name: 'CO₂RR 气体扩散电极 (预留模板)',
    shortName: 'CO₂RR · CO₂',
    equation: 'CO₂ + H₂O + 2e⁻ → CO + 2OH⁻',
    reactantName: 'CO₂',
    reactantLabel: '二氧化碳浓度 c(CO₂)',
    reactantUnit: 'mol/m³',
    molarMass: 44.01,
    electrons: 2,
    alphaC: 0.5,
    alphaA: 0.5,
    bulkDiffusivity: 1.64e-5,
    Hi: 1.2,
    kis: 8.0e-3,
    i0: 2.0e-3,
    cRef: 34.0,
    sigmaCarbon: 5000.0,
    defaults: {
      T: 298.15,
      RH: 0.95,
      cIn: 40.9,
      etaApp: 0.45,
      inletVelocity: 0.08,
      gdlPorosity: 0.72,
      mplPorosity: 0.48,
      clPorosity: 0.42,
      ptc: 0.50,
      ic: 0.40,
      seed: 42,
    },
    waterUptake(RH) {
      const rh = Math.max(0.15, Math.min(1.0, RH));
      return 0.043 + 17.18 * rh - 39.85 * rh * rh + 36.0 * rh * rh * rh;
    },
    ionomerDiffusivity(RH) {
      const lam = this.waterUptake(RH);
      return 1.6e-10 * Math.pow(Math.max(0.05, lam), 0.7);
    },
    protonConductivity(RH, T) {
      const lam = this.waterUptake(RH);
      return Math.max(0.1, 0.5139 * lam - 0.326) * Math.exp(1268.0 * (1.0 / 303.15 - 1.0 / T));
    },
  },
});

export function getChemistry(id = 'pemfc_orr') {
  return CHEMISTRY_PRESETS[id] || CHEMISTRY_PRESETS.pemfc_orr;
}
