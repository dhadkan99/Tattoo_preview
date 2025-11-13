# AR Tattoo Forearm Tracker

An augmented reality application that tracks your forearm and displays tattoo designs in real-time using MediaPipe, OpenCV, and a modern React TypeScript web UI.

## Features

- 🎨 **Real-time AR Tattoo Tracking** - Tracks your forearm and displays tattoo designs
- 🖼️ **Modern Web UI** - Built with Vite, React, and TypeScript
- 📹 **Live Camera Stream** - View AR tracking directly in your browser
- ⌨️ **Keyboard Controls** - Adjust size, rotation, and settings in real-time
- 🎯 **Smooth Tracking** - Advanced smoothing for stable tattoo placement
- 🌐 **No Separate Window** - Everything displayed in the web browser

## Requirements

### Python Dependencies
```bash
pip install opencv-python numpy mediapipe flask flask-cors
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### Node.js Dependencies (for React UI)
```bash
cd ui
npm install
```

## Setup

### 1. Install Python Dependencies
```bash
pip install opencv-python numpy mediapipe flask flask-cors
```

### 2. Install and Build React UI
```bash
cd ui
npm install
npm run build
cd ..
```

### 3. Add Tattoo Images
Place your tattoo design images (PNG, JPG, etc.) in the same directory as `live.py`.

## Usage

### Development Mode

For development, you can run the UI in dev mode separately:

**Terminal 1 - Python Backend:**
```bash
python live.py
```

**Terminal 2 - React UI (optional for dev):**
```bash
cd ui
npm run dev
```

Then open `http://127.0.0.1:5173` (Vite dev server) or `http://127.0.0.1:5000` (Flask serves built UI)

### Production Mode

**Build the UI first:**
```bash
cd ui
npm run build
cd ..
```

**Then run the Python server:**
```bash
python live.py
```

This will:
- Start the AR tracker with webcam
- Launch a web server at `http://127.0.0.1:5000`
- Stream camera feed to the web UI
- Serve the built React app from the Flask server
- **No separate OpenCV window will open** (everything is in the browser)

Open `http://127.0.0.1:5000` in your browser to see everything in one place.

### Command Line Options
```bash
python live.py --tattoo my_design.png    # Start with specific design
python live.py --scale 0.3               # Start with smaller size
python live.py --arm right               # Track right arm only
python live.py --no-server               # Disable web UI (OpenCV window only)
python live.py --window                  # Show OpenCV window alongside web UI
```

### Keyboard Controls
Press these keys while the web UI is focused:
- `+` or `=` - Increase tattoo size
- `-` - Decrease tattoo size
- `[` - Rotate counter-clockwise
- `]` - Rotate clockwise
- `d` - Toggle debug visualization (shows tracking points)
- `q` - Quit (in Python terminal)

### Web UI
1. Open `http://127.0.0.1:5000` in your browser
2. See the live camera feed with AR tattoo overlay at the top
3. Browse available tattoo designs below
4. Click on a design to select it
5. The selected design will appear on your forearm in the camera feed
6. Use keyboard controls to adjust the tattoo in real-time

## Project Structure

```
.
├── live.py              # Main Python application with Flask API
├── tattoo.png          # Default tattoo design
├── requirements.txt    # Python dependencies
├── ui/                  # React TypeScript UI (Vite)
│   ├── src/
│   │   ├── App.tsx     # Main React component
│   │   ├── App.css     # Styles
│   │   └── main.tsx    # Entry point
│   ├── dist/            # Built UI (generated)
│   ├── vite.config.ts  # Vite configuration
│   └── package.json
└── README.md
```

## Technology Stack

### Backend
- **Python 3.11+**
- **OpenCV** - Camera capture and image processing
- **MediaPipe** - Pose detection and tracking
- **Flask** - Web server and API
- **NumPy** - Numerical operations

### Frontend
- **Vite** - Build tool and dev server
- **React 19** - UI framework
- **TypeScript** - Type safety
- **CSS3** - Modern styling

## Troubleshooting

### Camera not working
- Check if your camera is connected and not being used by another application
- Try different camera indices: `python live.py --camera 1`

### Tattoo not tracking properly
- Enable debug mode with `d` key to see tracking points
- Adjust angle offset with `[` and `]` keys
- Make sure your arm is well-lit and visible to the camera

### Web UI not loading
- Make sure you built the React app: `cd ui && npm run build`
- Check if port 5000 is available
- Try accessing `http://127.0.0.1:5000` directly
- For development, you can use `npm run dev` in the ui folder

### Build Errors
- Make sure Node.js and npm are installed
- Run `npm install` in the ui directory
- Check that TypeScript is installed: `npm install -g typescript` (if needed)

## Development

### Running in Development Mode

1. Start the Python backend:
   ```bash
   python live.py
   ```

2. In another terminal, start the Vite dev server:
   ```bash
   cd ui
   npm run dev
   ```

3. Open `http://127.0.0.1:5173` for hot-reload development

The Vite dev server proxies API requests to the Flask backend automatically.

## License

Free to use and modify.
