"""
Example usage of the Lecture Speech Analysis System
"""

from lecture_analyzer import LectureAnalyzer
import os

def example_analysis():
    """Example of how to use the analyzer"""
    
    # Path to your audio/video file
    audio_file = "path/to/your/lecture.mp4"  # Change this to your file path
    
    if not os.path.exists(audio_file):
        print(f"Please update the audio_file path in this script.")
        print(f"Current path: {audio_file}")
        return
    
    # Initialize the analyzer with a model size
    # Options: "tiny", "base", "small", "medium", "large"
    # "base" is a good balance of speed and accuracy
    print("Initializing analyzer...")
    analyzer = LectureAnalyzer(model_size="base")
    
    # Perform complete analysis
    print("\nStarting analysis...")
    report = analyzer.analyze_lecture(audio_file)
    
    # Print formatted summary to console
    analyzer.print_summary(report)
    
    # Save detailed report to JSON file
    report_file = analyzer.save_report(report)
    print(f"\nDetailed report saved to: {report_file}")
    
    # Access specific metrics programmatically
    print("\n" + "="*60)
    print("Programmatic Access Example")
    print("="*60)
    print(f"Overall Score: {report['scores']['overall_score']}/100")
    print(f"Speaking Rate: {report['speech_metrics']['speaking_rate_wpm']} WPM")
    print(f"Vocabulary Richness: {report['nlp_features']['vocabulary_richness']:.3f}")
    print(f"First 200 chars of transcription: {report['transcription'][:200]}...")

if __name__ == "__main__":
    example_analysis()

