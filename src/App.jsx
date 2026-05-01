import { useState, useEffect, useMemo } from 'react';
import { initializeEngine, predictDispersity, predictSize } from './inference/onnxEngine';
import { LIPID_PROFILES, LIPID_NAMES_ACTIVE, LIPID_NAMES_DISABLED, DISSOLUTION_PARAMS } from './LipidData';
import './App.css';

// Debounce helper to prevent spamming WASM predictions on slider drag
function useDebouncedValue(value, delay) {
  const [debouncedValue, setDebouncedValue] = useState(value);
  useEffect(() => {
    const handler = setTimeout(() => setDebouncedValue(value), delay);
    return () => clearTimeout(handler);
  }, [value, delay]);
  return debouncedValue;
}

/**
 * Compute effective hydration parameter from physical inputs.
 * Based on Noyes-Whitney dissolution kinetics:
 *   dissolution_rate ∝ surface_area / lipid_barrier
 * 
 * @param {number} ssa - Specific Surface Area index (1=Small, 100=Large)
 * @param {number} lsRatio - Lecithin/Support mass ratio (%)
 * @returns {number} Effective parameter in [0.1, 1.0] range
 */
function computeHydrationParam(ssa, lsRatio) {
  const { ssaRange, lsRatioRange, outputRange, weights } = DISSOLUTION_PARAMS;

  // Specific Surface Area (SSA): 
  // Small SSA (1) -> Large particle -> slow dissolution -> Large liposome
  // Our model maps 1.0 to large liposomes, so Small SSA should give 1.0
  const normSSA = (ssaRange[1] - ssa) / (ssaRange[1] - ssaRange[0]);
  
  // Higher L/S ratio → more lipid barrier → slower dissolution → larger liposome
  const normLS = (lsRatio - lsRatioRange[0]) / 
                 (lsRatioRange[1] - lsRatioRange[0]);

  // Weighted composite
  const composite = weights.surfaceArea * normSSA + weights.lsRatio * normLS;
  return outputRange[0] + (outputRange[1] - outputRange[0]) * composite;
}

// Pure-SVG Normal Distribution Bell Curve (no chart lib dependency)
function NormalDistSVG({ sizeNm, lowerNm, upperNm, isCalculating }) {
  if (!sizeNm || sizeNm <= 0) {
    return <div style={{ height: '90px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'rgba(255,255,255,0.3)', fontSize: '12px' }}>Calculating...</div>;
  }

  const mu = sizeNm;
  const sigmaNm = Math.max((upperNm - lowerNm) / 2, 1);

  const W = 200, H = 68;
  const PAD_L = 10, PAD_R = 10;
  const plotW = W - PAD_L - PAD_R;
  const xMin = mu - 3.8 * sigmaNm;
  const xMax = mu + 3.8 * sigmaNm;

  const toSvgX = (v) => PAD_L + ((v - xMin) / (xMax - xMin)) * plotW;
  const gauss  = (x) => Math.exp(-0.5 * Math.pow((x - mu) / sigmaNm, 2));

  const N = 80;
  const pts = [];
  for (let i = 0; i <= N; i++) {
    const x = xMin + (i / N) * (xMax - xMin);
    const svgX = toSvgX(x);
    const svgY = 8 + (1 - gauss(x)) * (H - 20);
    pts.push([svgX, svgY]);
  }
  const polyPts = pts.map(p => `${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ');
  const fillPath = `M ${PAD_L},${H - 8} L ${pts.map(p => `${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' L ')} L ${W - PAD_R},${H - 8} Z`;

  const meanX = toSvgX(mu);
  const sigLoX = toSvgX(lowerNm);
  const sigHiX = toSvgX(upperNm);
  const baseY = H - 8;
  const peakY = 8;

  return (
    <svg 
      viewBox={`0 0 ${W} ${H}`} 
      style={{ width: '100%', height: '90px', display: 'block', overflow: 'visible', opacity: isCalculating ? 0.6 : 1, transition: 'opacity 0.2s' }}
    >
      <defs>
        <linearGradient id="bellGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#06b6d4" stopOpacity="0.55"/>
          <stop offset="100%" stopColor="#06b6d4" stopOpacity="0.04"/>
        </linearGradient>
        <clipPath id="sigmaClip">
          <rect x={sigLoX} y="0" width={sigHiX - sigLoX} height={H} />
        </clipPath>
      </defs>
      <path d={fillPath} fill="#06b6d4" fillOpacity="0.07" stroke="none" />
      <path d={fillPath} fill="url(#bellGrad)" stroke="none" clipPath="url(#sigmaClip)" />
      <polyline points={polyPts} fill="none" stroke="#06b6d4" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      <line x1={PAD_L} y1={baseY} x2={W - PAD_R} y2={baseY} stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
      <line x1={sigLoX} y1={peakY + 10} x2={sigLoX} y2={baseY} stroke="#06b6d4" strokeWidth="1" strokeDasharray="3,2" strokeOpacity="0.55" />
      <line x1={sigHiX} y1={peakY + 10} x2={sigHiX} y2={baseY} stroke="#06b6d4" strokeWidth="1" strokeDasharray="3,2" strokeOpacity="0.55" />
      <line x1={meanX} y1={peakY - 2} x2={meanX} y2={baseY} stroke="rgba(255,255,255,0.75)" strokeWidth="1.5" />
      <text x={sigLoX} y={H} textAnchor="end" dx="-3" fontSize="7.5" fill="#94a3b8">{lowerNm.toFixed(0)}</text>
      <text x={meanX} y={H} textAnchor="middle" fontSize="8.5" fill="#06b6d4" fontWeight="bold">{sizeNm.toFixed(1)}nm (μ)</text>
      <text x={sigHiX} y={H} textAnchor="start" dx="3" fontSize="7.5" fill="#94a3b8">{upperNm.toFixed(0)}</text>
      <text x={(sigLoX + sigHiX) / 2} y={peakY + 2} textAnchor="middle" fontSize="6.5" fill="#06b6d4" fillOpacity="0.7">AI Confidence Interval (±1σ)</text>
    </svg>
  );
}

function App() {
  const [lipid, setLipid] = useState('PC');
  const [chol, setChol] = useState(0);
  const [steric, setSteric] = useState(0);
  const [shear, setShear] = useState(1);
  const [ssa, setSsa] = useState(50);  // Specific Surface Area Index
  const [lsRatio, setLSRatio] = useState(28);              // %
  
  const [isAccordionOpen, setIsAccordionOpen] = useState(false);
  const [advanced, setAdvanced] = useState(LIPID_PROFILES['PC']);
  
  const [isEngineReady, setEngineReady] = useState(false);
  
  const [prediction, setPrediction] = useState({
    label: 0,
    pPoly: 0,
    sizeNm: 259.1,
    lowerNm: 221,
    upperNm: 312,
    std: 0.15,
    isCalculating: false
  });

  // Compute effective hydration parameter from physical inputs
  const effectiveHydration = useMemo(
    () => computeHydrationParam(ssa, lsRatio),
    [ssa, lsRatio]
  );

  const handleLipidSelect = (name) => {
    setLipid(name);
    const prof = LIPID_PROFILES[name];
    if (!prof) return;
    setChol(prof.defaultChol);
    setSteric(prof.defaultSteric);
    setSsa(prof.defaultSSA);
    setLSRatio(prof.defaultLSRatio);
    setAdvanced(prof);
  };

  useEffect(() => {
    initializeEngine().then(() => setEngineReady(true)).catch(console.error);
  }, []);

  const currentFeatures = useMemo(() => [
    chol, steric, shear, effectiveHydration,
    advanced.chainLength1, advanced.unsaturation1,
    advanced.chainLength2, advanced.unsaturation2,
    advanced.fractionCSP3, advanced.fr_unbrch_alkane
  ], [chol, steric, shear, effectiveHydration, advanced]);
  
  const debouncedFeatures = useDebouncedValue(currentFeatures, 50);

  useEffect(() => {
    if (!isEngineReady) return;
    let isMounted = true;
    
    async function runPrediction() {
      try {
        const dRes = await predictDispersity(debouncedFeatures);
        const modelKey = LIPID_PROFILES[lipid]?.modelKey || 'POPC';
        const sRes = await predictSize(modelKey, debouncedFeatures, shear);
        
        if (isMounted) {
          setPrediction({
            label: dRes.label,
            pPoly: dRes.pPoly,
            sizeNm: sRes.sizeNm,
            lowerNm: sRes.lowerNm,
            upperNm: sRes.upperNm,
            std: sRes.std,
            isCalculating: false
          });
        }
      } catch (err) {
        console.error("Inference Error", err);
      }
    }
    
    runPrediction();
    return () => { isMounted = false; };
  }, [debouncedFeatures, lipid, shear, isEngineReady]);

  const renderSlider = (label, value, setter, min, max, step, unit = '', optimal = null) => {
    let optLeft = 0, optWidth = 0;
    if (optimal) {
      optLeft = ((optimal[0] - min) / (max - min)) * 100;
      optWidth = ((optimal[1] - optimal[0]) / (max - min)) * 100;
    }
    
    return (
      <div className="input-row">
        <div className="input-header">
          <span className="input-label">
            {label}
            {optimal && <span style={{fontSize: '11px', color: '#10b981', marginLeft: '8px', fontWeight: '500'}}>(Optimal: {optimal[0]}-{optimal[1]}{unit})</span>}
          </span>
          <span className="input-value">{Number(value).toFixed(step < 1 ? 2 : 0)}{unit}</span>
        </div>
        <div style={{ position: 'relative', display: 'flex', alignItems: 'center', height: '24px' }}>
          <input 
            type="range" min={min} max={max} step={step} value={value}
            onChange={(e) => setter(Number(e.target.value))} 
            style={{ width: '100%', position: 'relative', zIndex: 2, background: 'transparent' }}
          />
          {/* Base track */}
          <div style={{ position: 'absolute', left: 0, right: 0, height: '4px', background: 'rgba(255,255,255,0.1)', borderRadius: '2px', zIndex: 0 }} />
          {/* Optimal zone highlight */}
          {optimal && (
            <div style={{
              position: 'absolute', left: `${optLeft}%`, width: `${optWidth}%`, height: '4px',
              background: '#10b981', borderRadius: '2px', zIndex: 1, opacity: 0.5
            }} />
          )}
        </div>
      </div>
    );
  };

  const renderQualitativeSlider = (label, value, setter, min, max, leftText, rightText, optimal = null) => {
    let optLeft = 0, optWidth = 0;
    if (optimal) {
      optLeft = ((optimal[0] - min) / (max - min)) * 100;
      optWidth = ((optimal[1] - optimal[0]) / (max - min)) * 100;
    }
    
    return (
      <div className="input-row">
        <div className="input-header" style={{ marginBottom: '8px' }}>
          <span className="input-label">
            {label}
            {optimal && <span style={{fontSize: '11px', color: '#10b981', marginLeft: '8px', fontWeight: '500'}}>(Optimal Range)</span>}
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <span style={{ fontSize: '12px', fontWeight: '600', color: 'rgba(255,255,255,0.4)', width: '35px', textAlign: 'right'}}>{leftText}</span>
          <div style={{ position: 'relative', flex: 1, display: 'flex', alignItems: 'center', height: '24px' }}>
            <input 
              type="range" min={min} max={max} step={1} value={value}
              onChange={(e) => setter(Number(e.target.value))} 
              style={{ width: '100%', position: 'relative', zIndex: 2, background: 'transparent' }}
            />
            {/* Base track */}
            <div style={{ position: 'absolute', left: 0, right: 0, height: '4px', background: 'rgba(255,255,255,0.1)', borderRadius: '2px', zIndex: 0 }} />
            {/* Optimal zone highlight */}
            {optimal && (
              <div style={{
                position: 'absolute', left: `${optLeft}%`, width: `${optWidth}%`, height: '4px',
                background: '#10b981', borderRadius: '2px', zIndex: 1, opacity: 0.5
              }} />
            )}
          </div>
          <span style={{ fontSize: '12px', fontWeight: '600', color: 'rgba(255,255,255,0.4)', width: '35px'}}>{rightText}</span>
        </div>
      </div>
    );
  };

  const renderLockedSlider = (label, displayValue, unit = '') => (
    <div className="input-row locked-row">
      <div className="input-header">
        <span className="input-label locked-label">
          <span className="lock-icon">🔒</span> {label}
        </span>
        <span className="input-value locked-value">{displayValue}{unit}</span>
      </div>
      <input type="range" min={0} max={100} value={50} disabled className="locked-slider" />
      <div className="locked-badge">Proprietary — Fixed in Demo</div>
    </div>
  );

  return (
    <div className="app-container">
      <header className="header">
        <div className="company-name">Dasan Pharmaceutical Co., Ltd.</div>
        <h1>EnveLipo™ AI</h1>
        <p>Food Grade Solid Support Liposome Platform</p>
      </header>

      {/* Primary Category Selector — Lecithin Components */}
      <div className="lipid-selector">
        {LIPID_NAMES_ACTIVE.map(name => (
          <button 
            key={name}
            className={`lipid-pill ${lipid === name ? 'active' : ''}`}
            onClick={() => handleLipidSelect(name)}
          >
            {name}
          </button>
        ))}
        {LIPID_NAMES_DISABLED.map(name => (
          <button 
            key={name}
            className="lipid-pill disabled-pill"
            disabled
            title="Available in full version"
          >
            {name}
          </button>
        ))}
      </div>

      {/* Core Inputs */}
      <div className="input-group glass-panel">
        {renderSlider("Membrane Stabilizer", chol, setChol, 0, 60, 1, "%")}
        {renderSlider("Steric Stabilizer", steric, setSteric, 0, 10, 0.5, "%")}
        
        {/* Shear Mode Toggle */}
        <div className="input-row" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
          <div className="input-header" style={{ marginBottom: '12px' }}>
            <span className="input-label">Mechanical Energy (Shear Force)</span>
          </div>
          <div style={{ display: 'flex', gap: '10px' }}>
            <button 
              className={`lipid-pill shear-btn ${shear === 1 ? 'active' : ''}`} 
              style={{ flex: 1, padding: '12px', fontSize: '14px', fontWeight: 'bold' }}
              onClick={() => setShear(1)}
            >
              Low Shear
            </button>
            <button 
              className={`lipid-pill shear-btn ${shear === 2 ? 'active' : ''}`} 
              style={{ flex: 1, padding: '12px', fontSize: '14px', fontWeight: 'bold' }}
              onClick={() => setShear(2)}
            >
              High Shear
            </button>
          </div>
        </div>
      </div>

      {/* Dissolution Kinetics — Two Physical Parameters */}
      <div className="input-group glass-panel">
        <div className="section-subtitle">Reconstitution Parameters</div>
        {renderQualitativeSlider("Specific Surface Area", ssa, setSsa, 1, 100, "Small", "Large", [60, 85])}
        {renderSlider("L/S Ratio (Lecithin / Support)", lsRatio, setLSRatio, 5, 40, 1, " %", [15, 25])}
      </div>

      {/* Locked Proprietary Parameters */}
      <div className="input-group glass-panel locked-section">
        <div className="locked-section-title">
          <span className="lock-icon">🔒</span> Process Control Parameters
        </div>
        {renderLockedSlider("Hydration Temperature", "25", " °C")}
        {renderLockedSlider("Aqueous Phase pH", "7.0", "")}
        {renderLockedSlider("Ionic Strength", "0.15", " M")}
      </div>

      {/* Accordion inputs */}
      <div className="accordion-header" onClick={() => setIsAccordionOpen(!isAccordionOpen)}>
        <span className="accordion-title">Advanced Chemical Properties</span>
        <span>{isAccordionOpen ? '▲' : '▼'}</span>
      </div>
      
      <div className={`accordion-content input-group glass-panel ${isAccordionOpen ? 'open' : ''}`} style={!isAccordionOpen ? {padding: 0, margin: 0, border: 'none'} : {}}>
        {renderSlider("Chain Length 1", advanced.chainLength1, (v) => setAdvanced({...advanced, chainLength1: v}), 10, 24, 1)}
        {renderSlider("Unsaturation 1", advanced.unsaturation1, (v) => setAdvanced({...advanced, unsaturation1: v}), 0, 6, 1)}
        {renderSlider("Chain Length 2", advanced.chainLength2, (v) => setAdvanced({...advanced, chainLength2: v}), 10, 24, 1)}
        {renderSlider("Unsaturation 2", advanced.unsaturation2, (v) => setAdvanced({...advanced, unsaturation2: v}), 0, 6, 1)}
        {renderSlider("Fraction CSP3", advanced.fractionCSP3, (v) => setAdvanced({...advanced, fractionCSP3: v}), 0.5, 1.0, 0.01)}
        {renderSlider("Unbranched Alkane", advanced.fr_unbrch_alkane, (v) => setAdvanced({...advanced, fr_unbrch_alkane: v}), 10, 40, 1)}
      </div>

      {/* Sticky Bottom Card */}
      <div className="sticky-card glass-panel">
        <div className="result-row">
          <span className="result-label">Dispersity State</span>
          {prediction.isCalculating ? (
            <span style={{ color: '#ccc'}}>Calculating...</span>
          ) : (
            <span className={`status-chip ${prediction.label === 0 ? 'mono' : 'poly'}`}>
              {prediction.label === 0 ? "Monodisperse" : "Polydisperse"} 
              {prediction.pPoly ? ` (${(Math.max(prediction.pPoly, 1 - prediction.pPoly) * 100).toFixed(1)}%)` : ''}
            </span>
          )}
        </div>
        
        <div className="result-row" style={{ marginTop: '16px'}}>
          <span className="result-label">Predicted Size</span>
          <span className="result-value highlight">
            {!prediction.isCalculating ? `${prediction.sizeNm.toFixed(1)} nm` : '-- nm'}
          </span>
        </div>

        <div className="bell-container">
          <NormalDistSVG
            sizeNm={prediction.sizeNm}
            lowerNm={prediction.lowerNm}
            upperNm={prediction.upperNm}
            isCalculating={prediction.isCalculating}
          />
        </div>

        {prediction.sizeNm > 420 && !prediction.isCalculating && (
          <div className="warning-banner">
            ⚠️ <span>Above 420nm: Prediction may exceed the model's high-precision design space.</span>
          </div>
        )}
      </div>

      <footer className="footer">
        <strong>Copyright © 2026 Dasan Pharmaceutical. All rights reserved.</strong>
        <p>
          EnveLipo™ Solid Support Liposome Technology by Dasan Pharmaceutical.<br/>
          AI-powered formulation optimization with real-time WASM inference.
        </p>
      </footer>
    </div>
  )
}

export default App;
