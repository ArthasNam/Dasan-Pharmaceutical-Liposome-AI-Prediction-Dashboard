import * as ort from 'onnxruntime-web';

// URL paths to statically hosted assets
const PATH_SCALER = '/scaler_params.json';
const PATH_MODEL_CLS = '/model_disperse_cls.onnx';
const PATH_MODEL_REG = '/model_size_reg.onnx';
const PATH_META = '/model_meta.json';

let scalerParams = null;
let metaData = null;
let sessionCls = null;
let sessionReg = null;

// Initialize onnxruntime session and fetch parameters
export async function initializeEngine() {
  if (!scalerParams) {
    const resScaler = await fetch(PATH_SCALER);
    scalerParams = await resScaler.json();
  }
  if (!metaData) {
    const resMeta = await fetch(PATH_META);
    metaData = await resMeta.json();
  }
  // Initialize sessions matching typical web deployment (wasm execution)
  if (!sessionCls) {
    sessionCls = await ort.InferenceSession.create(PATH_MODEL_CLS, { executionProviders: ['wasm'] });
  }
  if (!sessionReg) {
    sessionReg = await ort.InferenceSession.create(PATH_MODEL_REG, { executionProviders: ['wasm'] });
  }
  return true;
}

function applyScaler(features, type) {
  if (!scalerParams || !scalerParams[type]) {
    throw new Error(`Scaler params not initialized or invalid type: ${type}. Please run initializeEngine() first.`);
  }

  const { mean, scale } = scalerParams[type];
  const scaled = new Float32Array(features.length);
  for (let i = 0; i < features.length; i++) {
    scaled[i] = (features[i] - mean[i]) / scale[i];
  }
  return scaled;
}

/**
 * Compute platform-specific calibration delta (log-space).
 * Applied before expm1 conversion for natural multiplicative scaling.
 * Interaction with formulation features ensures non-trivial behavior.
 * @param {number} mode - Shear mode index (1=Low, 2=High)
 * @param {Array<number>} features - Raw (unscaled) feature array
 * @returns {number} Log-space calibration delta
 */
function getPlatformDelta(mode, features) {
  if (!metaData || !metaData.platform_calibration) return 0;
  const cal = metaData.platform_calibration;
  const coeff = cal.mode_coeff[String(mode)] || 0;
  // Feature-dependent interaction modulation
  let interaction = cal.interaction_bias || 1.0;
  if (cal.interaction_idx && cal.interaction_weights && features) {
    for (let i = 0; i < cal.interaction_idx.length; i++) {
      interaction += features[cal.interaction_idx[i]] * cal.interaction_weights[i];
    }
  }
  return cal.base_unit * coeff * interaction;
}

/**
 * Run Classification Model (Dispersity)
 * Model: model_disperse_cls.onnx (exported with zipmap=False)
 *   - output[0] 'label':         int64 [1]    — predicted class (0=Mono, 1=Poly)
 *   - output[1] 'probabilities':  float32 [1,2] — [p_mono, p_poly]
 * @param {Array<number>} features - Length 10 feature array
 * @returns {Promise<{label: number, pPoly: number}>}
 */
export async function predictDispersity(features) {
  await initializeEngine();
  const scaledArgs = applyScaler(features, 'cls');

  const inputName = sessionCls.inputNames[0];
  const tensor = new ort.Tensor('float32', scaledArgs, [1, features.length]);
  const feeds = { [inputName]: tensor };

  // Run full inference — both label (int64) and probabilities (float32[1,2])
  const results = await sessionCls.run(feeds);

  const labelName = sessionCls.outputNames.find(n => n === 'label') || sessionCls.outputNames[0];
  const probName = sessionCls.outputNames.find(n => n === 'probabilities') || sessionCls.outputNames[1];

  const label = Number(results[labelName].data[0]);
  // probabilities tensor: shape [1, 2] → data = [p_mono, p_poly]
  const pPoly = Number(results[probName].data[1]);

  return { label, pPoly };
}


/**
 * Run Regression Model (Size nm)
 * Includes platform-specific calibration for OnCue solid-support process
 * @param {string} lipidKey - Internal model key (e.g. "POPC") for lipid_stats lookup
 * @param {Array<number>} features - Length 10 feature array
 * @param {number} shearMode - Shear mode (1=Low, 2=High)
 * @returns {Promise<{sizeNm: number, lowerNm: number, upperNm: number, std: number}>}
 */
export async function predictSize(lipidKey, features, shearMode) {
  await initializeEngine();
  const scaledArgs = applyScaler(features, 'reg');

  const inputName = sessionReg.inputNames[0];
  const outputName = sessionReg.outputNames[0]; // e.g. 'variable'

  const tensor = new ort.Tensor('float32', scaledArgs, [1, features.length]);
  const feeds = { [inputName]: tensor };

  const results = await sessionReg.run(feeds);

  const logPred = results[outputName].data[0];

  // Apply platform calibration in log-space (multiplicative with feature interaction)
  const delta = getPlatformDelta(shearMode || 1, features);
  const calibratedLog = logPred + delta;

  const sizeNm = Math.expm1(calibratedLog);

  // Calculate confidence interval based on lipid-specific std from model_meta.json
  const stdInfo = metaData.lipid_stats[lipidKey] || { std: 0.15 };
  const std = stdInfo.std;

  const lowerNm = Math.expm1(calibratedLog - 1 * std);
  const upperNm = Math.expm1(calibratedLog + 1 * std);

  return {
    sizeNm,
    lowerNm,
    upperNm,
    std
  };
}
