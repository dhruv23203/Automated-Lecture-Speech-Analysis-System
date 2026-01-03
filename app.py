"""
Flask Web Application for Lecture Speech Analysis
"""

from flask import Flask, render_template, request, jsonify, send_file
import os
import json
from werkzeug.utils import secure_filename
from lecture_analyzer import LectureAnalyzer
import threading
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['SECRET_KEY'] = 'lecture-analysis-secret-key'

# Allowed file extensions
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'mp4', 'avi', 'mov', 'mkv', 'm4a', 'flac', 'ogg', 'webm'}

# Global variables for analysis status
analysis_status = {
    'in_progress': False,
    'progress': 0,
    'current_step': '',
    'result': None,
    'error': None
}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def analyze_file_async(filepath, model_size):
    """Run analysis in background thread"""
    global analysis_status
    
    try:
        analysis_status['in_progress'] = True
        analysis_status['progress'] = 10
        analysis_status['current_step'] = 'Loading Whisper model...'
        analysis_status['error'] = None
        
        # Initialize analyzer
        analyzer = LectureAnalyzer(model_size=model_size)
        
        analysis_status['progress'] = 30
        analysis_status['current_step'] = 'Transcribing audio...'
        
        # Perform analysis
        report = analyzer.analyze_lecture(filepath)
        
        analysis_status['progress'] = 90
        analysis_status['current_step'] = 'Generating report...'
        
        # Save report
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        report_path = f"reports/lecture_analysis_{timestamp}.json"
        os.makedirs('reports', exist_ok=True)
        analyzer.save_report(report, report_path)
        
        analysis_status['progress'] = 100
        analysis_status['current_step'] = 'Complete!'
        analysis_status['result'] = report
        analysis_status['in_progress'] = False
        
    except Exception as e:
        analysis_status['error'] = str(e)
        analysis_status['in_progress'] = False
        analysis_status['current_step'] = 'Error occurred'

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and start analysis"""
    global analysis_status
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    model_size = request.form.get('model_size', 'base')
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed. Supported: MP3, WAV, MP4, AVI, MOV, etc.'}), 400
    
    # Reset status
    analysis_status = {
        'in_progress': False,
        'progress': 0,
        'current_step': '',
        'result': None,
        'error': None
    }
    
    # Save uploaded file
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Start analysis in background thread
    thread = threading.Thread(target=analyze_file_async, args=(filepath, model_size))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'message': 'File uploaded and analysis started',
        'filename': filename
    })

@app.route('/status')
def get_status():
    """Get current analysis status"""
    return jsonify(analysis_status)

@app.route('/result')
def get_result():
    """Get analysis result"""
    if analysis_status['result']:
        return jsonify(analysis_status['result'])
    elif analysis_status['error']:
        return jsonify({'error': analysis_status['error']}), 500
    else:
        return jsonify({'message': 'Analysis not complete'}), 202

@app.route('/download/<filename>')
def download_file(filename):
    """Download analysis report"""
    reports_dir = 'reports'
    filepath = os.path.join(reports_dir, filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    print("\n" + "="*60)
    print("Lecture Speech Analysis Web Application")
    print("="*60)
    print("\nStarting server...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)


