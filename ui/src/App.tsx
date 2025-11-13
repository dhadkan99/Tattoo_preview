import { useState, useEffect } from 'react';
import './App.css';

const API_BASE = 'http://127.0.0.1:5000/api';

interface Tattoo {
  name: string;
  path: string;
}

function App() {
  const [tattoos, setTattoos] = useState<Tattoo[]>([]);
  const [selectedTattoo, setSelectedTattoo] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [cameraLoaded, setCameraLoaded] = useState(false);
  const [cameraRunning, setCameraRunning] = useState(false);
  const [videoFeedUrl] = useState(`http://127.0.0.1:5000/api/video_feed?t=${Date.now()}`);

  useEffect(() => {
    fetchTattoos();
    fetchCurrentTattoo();
    checkCameraStatus();

    // Keyboard controls
    const handleKeyPress = async (e: KeyboardEvent) => {
      const key = e.key.toLowerCase();
      let command: string | null = null;

      if (key === '+' || key === '=') {
        command = 'increase';
      } else if (key === '-') {
        command = 'decrease';
      } else if (key === '[') {
        command = 'rotate_ccw';
      } else if (key === ']') {
        command = 'rotate_cw';
      } else if (key === 'd') {
        command = 'toggle_debug';
      }

      if (command) {
        try {
          await fetch(`${API_BASE}/control`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({ command }),
          });
        } catch (err) {
          console.error('Failed to send command:', err);
        }
      }
    };

    window.addEventListener('keydown', handleKeyPress);
    return () => window.removeEventListener('keydown', handleKeyPress);
  }, []);

  const fetchTattoos = async () => {
    try {
      const response = await fetch(`${API_BASE}/tattoos`);
      const data = await response.json();
      const tattooList: Tattoo[] = (data.tattoos || []).map((name: string) => ({
        name,
        path: name,
      }));
      setTattoos(tattooList);
      setLoading(false);
    } catch (err) {
      setError('Failed to load tattoos. Make sure the Python server is running.');
      setLoading(false);
    }
  };

  const fetchCurrentTattoo = async () => {
    try {
      const response = await fetch(`${API_BASE}/current-tattoo`);
      const data = await response.json();
      setSelectedTattoo(data.tattoo);
    } catch (err) {
      console.error('Failed to fetch current tattoo:', err);
    }
  };

  const checkCameraStatus = async () => {
    try {
      const response = await fetch(`${API_BASE}/camera/status`);
      const data = await response.json();
      setCameraRunning(data.running);
    } catch (err) {
      console.error('Failed to check camera status:', err);
    }
  };

  const startCamera = async () => {
    try {
      const response = await fetch(`${API_BASE}/camera/start`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ camera: 0 }),
      });
      const data = await response.json();
      if (data.success) {
        setCameraRunning(true);
        setSuccess('Camera started');
        setTimeout(() => setSuccess(null), 3000);
      } else {
        setError(data.error || 'Failed to start camera');
      }
    } catch (err) {
      setError('Failed to start camera. Make sure the Python server is running.');
    }
  };

  const stopCamera = async () => {
    try {
      const response = await fetch(`${API_BASE}/camera/stop`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
      });
      const data = await response.json();
      if (data.success) {
        setCameraRunning(false);
        setCameraLoaded(false);
        setSuccess('Camera stopped');
        setTimeout(() => setSuccess(null), 3000);
      } else {
        setError(data.error || 'Failed to stop camera');
      }
    } catch (err) {
      setError('Failed to stop camera. Make sure the Python server is running.');
    }
  };

  const selectTattoo = async (tattoo: string) => {
    try {
      const response = await fetch(`${API_BASE}/select-tattoo`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ tattoo }),
      });
      const data = await response.json();
      if (data.success) {
        setSelectedTattoo(tattoo);
        setSuccess(`Selected: ${tattoo}`);
        setError(null);
        setTimeout(() => setSuccess(null), 3000);
      } else {
        setError(data.error || 'Failed to select tattoo');
        setSuccess(null);
      }
    } catch (err) {
      setError('Failed to select tattoo. Make sure the Python server is running.');
      setSuccess(null);
    }
  };

  if (loading) {
    return (
      <div className="app">
        <div className="container">
          <div className="loading">Loading tattoos...</div>
        </div>
      </div>
    );
  }

  return (
    <div className="app">
      <div className="container">
        <h1> AR Tattoo Tracker</h1>
        <p className="subtitle">Live AR tracking - See your tattoo on your forearm below</p>

        {/* Camera Feed - This is where AR is displayed */}
        <div className="camera-section">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '15px', flexWrap: 'wrap', gap: '10px' }}>
            <h2 className="camera-label" style={{ margin: 0, flex: 1, minWidth: '200px' }}>📹 Live AR Camera Feed</h2>
            {!cameraRunning ? (
              <button onClick={startCamera} className="camera-button start-button" style={{ flexShrink: 0 }}>
                ▶ START CAMERA
              </button>
            ) : (
              <button onClick={stopCamera} className="camera-button stop-button" style={{ flexShrink: 0 }}>
                ⏹ STOP CAMERA
              </button>
            )}
          </div>
          <p className="camera-hint">
            {cameraRunning 
              ? "Position your forearm in front of the camera to see the AR tattoo"
              : "Click 'Start Camera' to begin AR tracking"}
          </p>
          <div className="camera-container">
            {!cameraLoaded && (
              <div className="camera-loading">
                <div className="loading-spinner"></div>
                <div>Loading camera feed...</div>
              </div>
            )}
            <img 
              src={videoFeedUrl}
              alt="AR Camera Feed with Tattoo Overlay"
              className="camera-feed"
              style={{ display: cameraLoaded ? 'block' : 'none' }}
              onLoad={() => {
                if (!cameraLoaded) {
                  setCameraLoaded(true);
                  console.log('Video feed loaded successfully');
                }
              }}
              onError={(e) => {
                const target = e.target as HTMLImageElement;
                console.error('Video feed error - URL:', target.src, e);
                setCameraLoaded(false);
                const container = target.parentElement;
                if (container) {
                  const existingError = container.querySelector('.camera-error');
                  if (!existingError) {
                    const errorDiv = document.createElement('div');
                    errorDiv.className = 'camera-error';
                    errorDiv.innerHTML = '<div>⚠️ Camera feed not available</div><div style="margin-top: 10px; font-size: 0.9em;">Check browser console for details</div><div style="margin-top: 5px; font-size: 0.9em;">Make sure Python server is running: <code>python live.py</code></div>';
                    container.appendChild(errorDiv);
                  }
                }
              }}
            />
          </div>
        </div>

        {error && (
          <div className="message error">
            {error}
          </div>
        )}

        {success && (
          <div className="message success">
            {success}
          </div>
        )}

        <h2 className="section-title">Select Tattoo Design</h2>

        {tattoos.length === 0 ? (
          <div className="empty-state">
            <p>No tattoo images found in the directory.</p>
            <p>Add PNG, JPG, or other image files to the same folder as live.py</p>
          </div>
        ) : (
          <div className="tattoo-grid">
            {tattoos.map((tattoo) => (
              <div
                key={tattoo.name}
                className={`tattoo-card ${selectedTattoo === tattoo.name ? 'selected' : ''}`}
                onClick={() => selectTattoo(tattoo.name)}
              >
                <div className="tattoo-preview">
                  <img
                    src={`http://127.0.0.1:5000/${tattoo.path}`}
                    alt={tattoo.name}
                    onError={(e) => {
                      const target = e.target as HTMLImageElement;
                      target.src = 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="200" height="200"%3E%3Crect fill="%23ddd" width="200" height="200"/%3E%3Ctext fill="%23999" font-family="sans-serif" font-size="14" x="50%25" y="50%25" text-anchor="middle" dy=".3em"%3EImage%3C/text%3E%3C/svg%3E';
                    }}
                  />
                </div>
                <div className="tattoo-name">{tattoo.name}</div>
                {selectedTattoo === tattoo.name && (
                  <div className="selected-badge">✓ Selected</div>
                )}
              </div>
            ))}
          </div>
        )}

        <div className="info">
          <p>💡 <strong>Where to see AR:</strong> Look at the <strong>"📹 Live AR Camera Feed"</strong> section at the top of this page. The selected tattoo design will appear on your forearm in that camera feed.</p>
          <p><strong>Controls</strong> (press keys while this page is focused):</p>
          <ul>
            <li><kbd>+</kbd> / <kbd>-</kbd> to resize tattoo</li>
            <li><kbd>[</kbd> / <kbd>]</kbd> to rotate tattoo</li>
            <li><kbd>d</kbd> to toggle debug mode (shows tracking points)</li>
            <li><kbd>q</kbd> to quit (in Python terminal)</li>
          </ul>
          <p style={{marginTop: '15px', paddingTop: '15px', borderTop: '1px solid #ddd'}}>
            <strong>Note:</strong> No separate camera window will open. Everything is displayed in this web interface.
          </p>
        </div>
      </div>
    </div>
  );
}

export default App;
