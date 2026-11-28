
import { useEffect, useRef, useState } from 'react';

import {
  CloudUpload,
  Image as ImageIcon,
  Zap,
  ShieldCheck,
  RotateCcw,
  Download,
  ArrowRight,
  Timer,
  Cpu,
  Layers,
  Info,
  AlertCircle,
  CheckCircle2,
} from 'lucide-react';


const formats = [
  'image/png',
  'image/jpeg',
  'image/webp',
];

const models = {
  auto: {
    name: 'Automatic Selection',
    description:
      'MobileNetV3-Small detects rain severity and automatically selects PReNet6 or Restormer.',
  },
  prenet: {
    name: 'PReNet6',
    description:
      'Pretrained image restoration for Light-rain conditions.',
  },
  restormer: {
    name: 'Fine-tuned Restormer',
    description:
      'Heavy-rain restoration using our fine-tuned Restormer model.',
  },
};


function Metric({ icon: Icon, label, value, suffix }) {
  return (
    <div className="metric">
      <span className="metric-icon">
        <Icon size={18} />
      </span>

      <div>
        <p>{label}</p>

        <strong>{value ?? '—'}</strong>

        {suffix && <small> {suffix}</small>}
      </div>
    </div>
  );
}


function signedNumber(value, decimals = 2) {
  if (typeof value !== 'number') return 'N/A';

  return `${value > 0 ? '+' : ''}${value.toFixed(decimals)}`;
}


function percentage(value) {
  if (typeof value !== 'number') return '—';

  return `${(value * 100).toFixed(2)}%`;
}


function psnrText(value) {
  return value == null
    ? 'Perfect match'
    : `${value.toFixed(2)} dB`;
}


function qualityInterpretation(quality) {
  if (!quality?.available) {
    return 'A matching clean reference is required to evaluate reconstruction quality.';
  }

  const psnrGain = quality.psnr_gain;
  const ssimGain = quality.ssim_gain;

  if (psnrGain === null) {
    return (
      'At least one image is a perfect pixel match to the clean reference. ' +
      'Review the individual metric values.'
    );
  }

  if (psnrGain > 0 && ssimGain > 0) {
    return (
      'Both metrics improved. The restored image has lower reconstruction ' +
      'error and greater structural similarity to the clean reference.'
    );
  }

  if (psnrGain < 0 && ssimGain < 0) {
    return (
      'Both metrics decreased. The restored result is less similar ' +
      'to the clean reference according to these measurements.'
    );
  }

  if (psnrGain === 0 && ssimGain === 0) {
    return (
      'The displayed metrics are unchanged compared with the rainy input.'
    );
  }

  return (
    'The metrics show mixed results. Inspect the restored image ' +
    'and the clean reference before drawing a conclusion.'
  );
}


function QualitySection({ quality }) {
  if (!quality) {
    return null;
  }

  return (
    <div
      className="quality-section"
      style={{
        marginTop: '24px',
        paddingTop: '16px',
        borderTop: '1px solid rgba(150,150,150,0.2)',
      }}
    >
      <div className="section-head">
        <div>
          <span className="step">
            03 / QUALITY
          </span>

          <h2>Restoration Quality</h2>
        </div>

        {quality.available && (
          <span className="complete">
            <CheckCircle2 size={15} />
            Evaluated
          </span>
        )}
      </div>

      {quality.available ? (
        <>
          <div className="metrics">
            <Metric
              icon={Zap}
              label="Restored PSNR"
              value={psnrText(quality.restored_psnr)}
            />

            <Metric
              icon={ShieldCheck}
              label="Restored SSIM"
              value={quality.restored_ssim.toFixed(4)}
            />

            <Metric
              icon={ArrowRight}
              label="PSNR Improvement"
              value={
                quality.psnr_gain == null
                  ? 'N/A'
                  : signedNumber(quality.psnr_gain, 2)
              }
              suffix={
                quality.psnr_gain == null
                  ? ''
                  : 'dB'
              }
            />

            <Metric
              icon={Layers}
              label="SSIM Improvement"
              value={signedNumber(
                quality.ssim_gain,
                4,
              )}
            />
          </div>

          <div
            className="notice"
            style={{ marginTop: '16px' }}
          >
            <Info size={16} />

            <span>
              <b>Quality interpretation</b>

              <p style={{ marginTop: '8px' }}>
                {qualityInterpretation(quality)}
              </p>

              <p style={{ marginTop: '8px' }}>
                <b>PSNR:</b> Higher PSNR generally
                indicates lower pixel reconstruction
                error compared with the clean image.
              </p>

              <p style={{ marginTop: '8px' }}>
                <b>SSIM:</b> Values closer to 1 indicate
                greater structural similarity to the
                clean reference.
              </p>
            </span>
          </div>

          <div
            className="metrics"
            style={{ marginTop: '14px' }}
          >
            <Metric
              icon={ImageIcon}
              label="Rainy Image PSNR"
              value={psnrText(quality.rainy_psnr)}
            />

            <Metric
              icon={ImageIcon}
              label="Rainy Image SSIM"
              value={quality.rainy_ssim.toFixed(4)}
            />
          </div>

          <p
            className="result-note"
            style={{ marginTop: '10px' }}
          >
            Evaluated using the supplied clean reference
            at{' '}
            {quality.evaluation_resolution?.join(' × ')}
            {' '}pixels. Both rainy and restored outputs
            are compared at the same resolution.
          </p>
        </>
      ) : (
        <div className="notice">
          <Info size={16} />

          <span>
            <b>PSNR: Not available</b>

            <p style={{ marginTop: '6px' }}>
              <b>SSIM: Not available</b>
            </p>

            <p style={{ marginTop: '8px' }}>
              {quality.message ||
                'Upload a matching clean reference image to calculate PSNR and SSIM.'}
            </p>
          </span>
        </div>
      )}
    </div>
  );
}


export default function App() {
  const [file, setFile] = useState(null);
  const [cleanFile, setCleanFile] = useState(null);

  const [preview, setPreview] = useState('');
  const [maxSide, setMaxSide] = useState(256);

  const [selectedModel, setSelectedModel] = useState('auto');

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const [connected, setConnected] = useState(null);
  const [backendInfo, setBackendInfo] = useState(null);

  const [dragOver, setDragOver] = useState(false);
  const [split, setSplit] = useState(50);

  const chooser = useRef(null);
  const cleanChooser = useRef(null);


  // -------------------------------------------------------
  // Check backend connection
  // -------------------------------------------------------

  useEffect(() => {
    fetch('/api/health')
      .then((response) => {
        if (!response.ok) {
          throw new Error('Backend unavailable');
        }

        return response.json();
      })
      .then((data) => {
        setConnected(true);
        setBackendInfo(data);
      })
      .catch(() => {
        setConnected(false);
        setBackendInfo(null);
      });
  }, []);


  // -------------------------------------------------------
  // Preview uploaded rainy image
  // -------------------------------------------------------

  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }

    const url = URL.createObjectURL(file);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);


  // -------------------------------------------------------
  // File selection
  // -------------------------------------------------------

  function selectFile(candidate) {
    setError('');
    setResult(null);

    if (!candidate) return;

    if (!formats.includes(candidate.type)) {
      setError(
        'Please upload a PNG, JPG or WEBP image.'
      );
      return;
    }

    if (candidate.size > 12 * 1024 * 1024) {
      setError(
        'The rainy image exceeds the 12 MB limit.'
      );
      return;
    }

    setFile(candidate);

    // A previously selected clean reference might
    // belong to a different rainy image.
    setCleanFile(null);

    if (cleanChooser.current) {
      cleanChooser.current.value = '';
    }
  }


  function selectCleanFile(candidate) {
    setError('');
    setResult(null);

    if (!candidate) {
      setCleanFile(null);
      return;
    }

    if (!formats.includes(candidate.type)) {
      setError(
        'The clean reference must be PNG, JPG or WEBP.'
      );
      return;
    }

    if (candidate.size > 12 * 1024 * 1024) {
      setError(
        'The clean reference is too large.'
      );
      return;
    }

    setCleanFile(candidate);
  }


  function changeModel(value) {
    if (loading) return;

    setSelectedModel(value);
    setResult(null);
    setError('');
  }


  // -------------------------------------------------------
  // Restore image
  // -------------------------------------------------------

  async function restore() {
    if (!file || loading) return;

    setLoading(true);
    setError('');
    setResult(null);

    try {
      if (
        backendInfo?.mode !== 'adaptive_restoration' ||
        !backendInfo?.automatic_routing_enabled
      ) {
        throw new Error(
          'The updated adaptive Flask backend is not running.'
        );
      }

      const payload = new FormData();

      payload.append('image', file);
      payload.append('model', selectedModel);
      payload.append('max_side', String(maxSide));

      if (cleanFile) {
        payload.append('clean_image', cleanFile);
      }

      const response = await fetch('/api/restore', {
        method: 'POST',
        body: payload,
      });

      let data;

      try {
        data = await response.json();
      } catch {
        throw new Error(
          'The backend returned an invalid response.'
        );
      }

      if (!response.ok) {
        throw new Error(
          data.error || 'Image processing failed.'
        );
      }

      const expectedMode =
        selectedModel === 'auto'
          ? 'automatic'
          : `direct_${selectedModel}`;

      if (data.mode !== expectedMode) {
        throw new Error(
          'The backend executed an unexpected restoration mode.'
        );
      }

      setResult(data);
      setSplit(50);
    } catch (err) {
      setError(
        err.message || 'Image processing failed.'
      );
    } finally {
      setLoading(false);
    }
  }


  function reset() {
    setFile(null);
    setCleanFile(null);
    setResult(null);

    setError('');
    setSplit(50);

    if (chooser.current) {
      chooser.current.value = '';
    }

    if (cleanChooser.current) {
      cleanChooser.current.value = '';
    }
  }


  // -------------------------------------------------------
  // Result information
  // -------------------------------------------------------

  const classification = result?.classification;

  const blocked =
    result?.status === 'blocked_uncertain';

  const completed =
    result?.status === 'restoration_completed';

  const selectedRestormer =
    selectedModel === 'restormer';

  const stageLabel =
    result?.selected_model === 'restormer'
      ? 'Tiles processed'
      : 'Recurrent stages';

  const stageValue =
    result?.selected_model === 'restormer'
      ? result?.tiles_processed
      : result?.recurrent_stages;


  // -------------------------------------------------------
  // Application UI
  // -------------------------------------------------------

  return (
    <main className="app">

      {/* HEADER */}

      <header className="header">
        <div className="brand">
          <span className="mark">
            <Layers size={21} />
          </span>

          <span>
            ADAPTIVE <b>VISION</b>
            <small>RAIN RESTORATION LAB</small>
          </span>
        </div>

        <div className="status">
          <span
            className={`status-dot ${
              connected === true
                ? 'online'
                : connected === false
                  ? 'offline'
                  : ''
            }`}
          />

          {connected === null
            ? 'Checking backend'
            : connected
              ? 'Backend connected'
              : 'Backend unavailable'}
        </div>
      </header>


      {/* HERO */}

      <section className="hero">
        <div className="eyebrow">
          <span className="pill">
            ADAPTIVE RAIN RESTORATION
          </span>

          <span>
            Computer Vision / Deep Learning
          </span>
        </div>

        <h1>
          See through <em>the rain.</em>
        </h1>

        <p>
          Upload a rainy image, automatically identify
          rain severity, and restore the image using
          PReNet6 or fine-tuned Restormer.
        </p>

        <div className="hero-points">
          <span>
            <ShieldCheck size={15} />
            Local processing
          </span>

          <span>
            <Zap size={15} />
            CUDA accelerated
          </span>

          <span>
            <ImageIcon size={15} />
            Quality evaluation
          </span>
        </div>
      </section>


      <div className="workspace">

        {/* INPUT PANEL */}

        <section className="panel upload-panel">

          <div className="section-head">
            <div>
              <span className="step">
                01 / INPUT
              </span>

              <h2>Rainy image</h2>
            </div>

            <button
              className="text-btn"
              onClick={reset}
              disabled={!file || loading}
            >
              <RotateCcw size={15} />
              Reset
            </button>
          </div>


          {/* Rainy image upload */}

          <input
            ref={chooser}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) =>
              selectFile(e.target.files?.[0])
            }
          />

          <div
            className={`dropzone ${
              dragOver ? 'over' : ''
            } ${preview ? 'has-image' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);

              selectFile(
                e.dataTransfer.files?.[0]
              );
            }}
            onClick={() =>
              chooser.current?.click()
            }
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (
                e.key === 'Enter' ||
                e.key === ' '
              ) {
                e.preventDefault();
                chooser.current?.click();
              }
            }}
          >
            {preview ? (
              <>
                <img
                  className="uploaded-image"
                  src={preview}
                  alt="Selected rainy image"
                />

                <div className="image-overlay">
                  Click to change image
                </div>
              </>
            ) : (
              <div className="empty-upload">
                <span className="upload-icon">
                  <CloudUpload size={32} />
                </span>

                <strong>
                  Drop your rainy image here
                </strong>

                <p>
                  or click to browse your files
                </p>

                <small>
                  PNG, JPG, WEBP · up to 12 MB
                </small>
              </div>
            )}
          </div>


          {file && (
            <div className="filename">
              <ImageIcon size={16} />

              <span title={file.name}>
                {file.name}
              </span>

              <small>
                {(file.size / 1048576).toFixed(2)}
                {' '}MB
              </small>
            </div>
          )}


          {/* Clean reference upload */}

          <div
            className="setting"
            style={{ marginTop: '20px' }}
          >
            <div>
              <label htmlFor="clean-reference">
                Clean Reference Image
              </label>

              <p>
                Optional · Required for PSNR and SSIM
              </p>
            </div>

            <input
              ref={cleanChooser}
              id="clean-reference"
              type="file"
              accept="image/png,image/jpeg,image/webp"
              disabled={loading}
              onChange={(e) =>
                selectCleanFile(e.target.files?.[0])
              }
              style={{
                maxWidth: '170px',
                fontSize: '11px',
              }}
            />
          </div>


          {cleanFile && (
            <div className="filename">
              <CheckCircle2 size={16} />

              <span title={cleanFile.name}>
                {cleanFile.name}
              </span>

              <small>
                Reference selected
              </small>
            </div>
          )}


          {/* Model selection */}

          <div className="setting">
            <div>
              <label htmlFor="model-selection">
                Restoration mode
              </label>

              <p>
                Automatic or manual selection
              </p>
            </div>

            <select
              id="model-selection"
              value={selectedModel}
              onChange={(e) =>
                changeModel(e.target.value)
              }
              disabled={loading}
            >
              <option value="auto">
                Automatic - Detect Rain Severity
              </option>

              <option value="prenet">
                Light Rain - PReNet6
              </option>

              <option value="restormer">
                Heavy Rain - Fine-tuned Restormer
              </option>
            </select>
          </div>


          <div className="notice">
            <Info size={16} />

            <span>
              <b>{models[selectedModel].name}</b>
              {' — '}
              {models[selectedModel].description}
            </span>
          </div>


          {/* PReNet resolution */}

          {!selectedRestormer && (
            <div className="setting">
              <div>
                <label htmlFor="resolution">
                  PReNet maximum processing dimension
                </label>

                <p>
                  Applied when the selected model is PReNet
                </p>
              </div>

              <select
                id="resolution"
                value={maxSide}
                disabled={loading}
                onChange={(e) =>
                  setMaxSide(Number(e.target.value))
                }
              >
                {[128, 256, 384, 512].map(
                  (size) => (
                    <option
                      key={size}
                      value={size}
                    >
                      {size} px
                    </option>
                  )
                )}
              </select>
            </div>
          )}


          {/* Heavy-rain notice */}

          {selectedModel !== 'prenet' && (
            <div className="notice">
              <Info size={16} />

              <span>
                Heavy-rain restoration uses
                full-resolution overlapping tiles,
                up to 1.2 megapixels.
              </span>
            </div>
          )}


          {/* Restore button */}

          <button
            className="primary"
            onClick={restore}
            disabled={
              !file ||
              loading ||
              connected === false
            }
          >
            {loading ? (
              <>
                <span className="spinner" />
                Processing image...
              </>
            ) : (
              <>
                {selectedModel === 'auto'
                  ? 'Analyze and Restore'
                  : `Restore with ${models[selectedModel].name}`}

                <ArrowRight size={18} />
              </>
            )}
          </button>


          {error && (
            <div className="error">
              <AlertCircle size={17} />
              {error}
            </div>
          )}


          <div className="notice">
            <Info size={16} />

            <span>
              <b>About quality evaluation:</b>
              {' '}
              Upload a matching rain-free image
              to calculate PSNR and SSIM.
              Without a clean reference, the
              quality scores will be unavailable.
            </span>
          </div>
        </section>


        {/* RESULTS PANEL */}

        <section className="panel results-panel">

          <div className="section-head">
            <div>
              <span className="step">
                02 / OUTPUT
              </span>

              <h2>Restoration result</h2>
            </div>

            {completed && (
              <span className="complete">
                <CheckCircle2 size={15} />
                Completed
              </span>
            )}
          </div>


          {/* Severity classification */}

          {classification && (
            <div className="notice">
              <Info size={16} />

              <span>
                <b>Predicted severity:</b>
                {' '}
                {classification.predicted_class}

                {' · '}

                <b>Confidence:</b>
                {' '}
                {percentage(classification.confidence)}

                {' · '}

                <b>Classification time:</b>
                {' '}
                {result.classification_seconds}s

                {classification.probabilities && (
                  <p style={{ marginTop: '8px' }}>
                    Light:{' '}
                    {percentage(
                      classification.probabilities.Light
                    )}

                    {' · '}

                    Heavy:{' '}
                    {percentage(
                      classification.probabilities.Heavy
                    )}
                  </p>
                )}
              </span>
            </div>
          )}


          {/* Uncertain predictions */}

          {blocked && (
            <div className="error">
              <AlertCircle size={18} />

              <div>
                <strong>
                  Automatic restoration blocked
                </strong>

                <p>
                  {result.message}
                </p>

                <div style={{ marginTop: '10px' }}>
                  <button
                    className="text-btn"
                    onClick={() =>
                      changeModel('prenet')
                    }
                  >
                    Select Light / PReNet
                  </button>

                  {' '}

                  <button
                    className="text-btn"
                    onClick={() =>
                      changeModel('restormer')
                    }
                  >
                    Select Heavy / Restormer
                  </button>
                </div>
              </div>
            </div>
          )}


          {/* Successful restoration */}

          {completed ? (
            <>
              <div className="notice">
                <CheckCircle2 size={16} />

                <span>
                  <b>Executed model:</b>
                  {' '}
                  {result.model}

                  {' · '}

                  {result.mode === 'automatic'
                    ? 'Automatically selected'
                    : 'Manually selected'}
                </span>
              </div>


              {/* Before / after comparison */}

              <div className="viewer">
                <div className="viewer-image">

                  <img
                    src={result.restored_url}
                    alt="Restored image"
                  />

                  <div
                    className="compare-overlay"
                    style={{
                      clipPath:
                        `inset(0 ${100 - split}% 0 0)`,
                    }}
                  >
                    <img
                      src={result.input_url}
                      alt="Original rainy image"
                    />
                  </div>

                  <div
                    className="split-line"
                    style={{
                      left: `${split}%`,
                    }}
                  >
                    <span>↔</span>
                  </div>

                  <input
                    aria-label="Slide to compare images"
                    className="compare-slider"
                    type="range"
                    min="0"
                    max="100"
                    value={split}
                    onChange={(e) =>
                      setSplit(Number(e.target.value))
                    }
                  />
                </div>

                <div className="compare-labels">
                  <span>
                    BEFORE · RAINY
                  </span>

                  <span>
                    AFTER · RESTORED
                  </span>
                </div>
              </div>


              {/* Download */}

              <div className="result-actions">
                <a
                  className="download"
                  href={result.restored_url}
                  download={`restored_${result.request_id}.png`}
                >
                  <Download size={17} />
                  Save restored image
                </a>

                <a
                  className="subtle-link"
                  href={result.input_url}
                  target="_blank"
                  rel="noreferrer"
                >
                  View original
                </a>
              </div>


              {/* Processing metrics */}

              <div className="metrics">
                <Metric
                  icon={Timer}
                  label="Inference Time"
                  value={result.inference_seconds}
                  suffix="sec"
                />

                <Metric
                  icon={Cpu}
                  label="GPU Memory"
                  value={
                    result.peak_gpu_allocated_mib
                    ?? 'CPU'
                  }
                  suffix={
                    result.peak_gpu_allocated_mib != null
                      ? 'MiB'
                      : ''
                  }
                />

                <Metric
                  icon={ImageIcon}
                  label="Restored Resolution"
                  value={
                    result.output_size?.join(' × ')
                  }
                />

                <Metric
                  icon={Layers}
                  label={stageLabel}
                  value={stageValue}
                />
              </div>

              <p className="result-note">
                Original:{' '}
                {result.original_size?.join(' × ')}

                {' · '}

                Total:{' '}
                {result.total_processing_seconds}s

                {' · '}

                {result.device?.toUpperCase()}
              </p>


              {result.warning && (
                <div className="notice">
                  <AlertCircle size={16} />

                  <span>
                    {result.warning}
                  </span>
                </div>
              )}


              {/* New PSNR and SSIM section */}

              <QualitySection quality={result.quality} />

            </>
          ) : !blocked ? (
            <div className="empty-result">
              <div className="empty-art">
                <span className="art-top" />
                <span className="art-bottom" />

                <ImageIcon size={40} />
              </div>

              <h3>
                {loading
                  ? 'Analyzing and restoring image'
                  : 'Your results appear here'}
              </h3>

              <p>
                {loading
                  ? 'Processing your image using the selected restoration pipeline.'
                  : 'Upload a rainy image to view the restoration result, processing details and quality metrics.'}
              </p>
            </div>
          ) : null}

        </section>
      </div>


      {/* FOOTER */}

      <footer>
        <span>
          ADAPTIVE VISION INTELLIGENCE · B.TECH MAJOR PROJECT
        </span>

        <span>
          MobileNetV3-Small · PReNet6 · Fine-tuned Restormer
        </span>
      </footer>
    </main>
  );
}
