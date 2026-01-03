"""
Automated Lecture Speech Analysis System
Analyzes teacher's verbal communication skills from lecture videos/audio
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import whisper
import librosa
from collections import Counter
import re

class LectureAnalyzer:
    """Main class for analyzing lecture speech"""
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize the analyzer with Whisper model
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
        """
        print(f"Loading Whisper model: {model_size}...")
        self.model = whisper.load_model(model_size)
        print("Model loaded successfully!")
        
    def transcribe_audio(self, audio_path: str) -> Dict:
        """
        Convert lecture audio to text using Whisper
        
        Args:
            audio_path: Path to audio/video file
            
        Returns:
            Dictionary with transcription and segments
        """
        print(f"Transcribing audio from: {audio_path}")
        result = self.model.transcribe(audio_path, verbose=False)
        
        transcription = {
            'full_text': result['text'],
            'segments': result['segments'],
            'language': result.get('language', 'en')
        }
        
        print(f"Transcription complete. Text length: {len(transcription['full_text'])} characters")
        return transcription
    
    def extract_speech_metrics(self, audio_path: str, transcription: Dict) -> Dict:
        """
        Extract speech quality metrics: speaking rate, pauses, clarity
        
        Args:
            audio_path: Path to audio file
            transcription: Transcription dictionary with segments
            
        Returns:
            Dictionary with speech quality metrics
        """
        print("Extracting speech quality metrics...")
        
        # Load audio for analysis
        y, sr = librosa.load(audio_path, sr=None)
        duration = len(y) / sr  # Total duration in seconds
        
        # Calculate speaking rate (words per minute)
        full_text = transcription['full_text']
        word_count = len(full_text.split())
        speaking_rate = (word_count / duration) * 60 if duration > 0 else 0
        
        # Analyze pauses from segments
        segments = transcription['segments']
        pause_times = []
        pause_durations = []
        
        for i in range(len(segments) - 1):
            current_end = segments[i]['end']
            next_start = segments[i + 1]['start']
            pause_duration = next_start - current_end
            
            if pause_duration > 0.3:  # Pauses longer than 300ms
                pause_times.append((current_end, next_start))
                pause_durations.append(pause_duration)
        
        avg_pause_duration = np.mean(pause_durations) if pause_durations else 0
        total_pause_time = sum(pause_durations)
        pause_ratio = total_pause_time / duration if duration > 0 else 0
        
        # Calculate clarity metrics (based on word confidence if available)
        # Using segment-level confidence scores
        confidences = [seg.get('no_speech_prob', 0) for seg in segments]
        avg_confidence = 1 - np.mean(confidences) if confidences else 0.5
        
        # Calculate articulation rate (syllables per second approximation)
        # Simple approximation: average word length
        words = full_text.split()
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        articulation_rate = speaking_rate / (avg_word_length * 0.3) if avg_word_length > 0 else 0
        
        metrics = {
            'speaking_rate_wpm': round(speaking_rate, 2),
            'total_duration_seconds': round(duration, 2),
            'word_count': word_count,
            'pause_count': len(pause_durations),
            'avg_pause_duration_seconds': round(avg_pause_duration, 2),
            'total_pause_time_seconds': round(total_pause_time, 2),
            'pause_ratio': round(pause_ratio, 3),
            'clarity_score': round(avg_confidence, 3),
            'articulation_rate': round(articulation_rate, 2)
        }
        
        print("Speech metrics extracted successfully")
        return metrics
    
    def analyze_nlp_features(self, transcription: Dict) -> Dict:
        """
        Apply NLP techniques to analyze fluency, vocabulary richness, 
        sentence coherence, and content quality
        
        Args:
            transcription: Transcription dictionary
            
        Returns:
            Dictionary with NLP analysis results
        """
        print("Analyzing NLP features...")
        
        full_text = transcription['full_text']
        words = full_text.lower().split()
        
        # 1. Vocabulary Richness Analysis
        unique_words = set(words)
        total_words = len(words)
        vocabulary_richness = len(unique_words) / total_words if total_words > 0 else 0
        
        # Calculate lexical diversity (Type-Token Ratio)
        word_freq = Counter(words)
        lexical_diversity = len(unique_words) / total_words if total_words > 0 else 0
        
        # Average word length (indicator of vocabulary sophistication)
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        
        # 2. Fluency Analysis
        # Sentence count and average sentence length
        sentences = re.split(r'[.!?]+', full_text)
        sentences = [s.strip() for s in sentences if s.strip()]
        avg_sentence_length = total_words / len(sentences) if sentences else 0
        
        # Filler word detection (common fillers)
        fillers = ['um', 'uh', 'er', 'ah', 'like', 'you know', 'so', 'well']
        filler_count = sum([words.count(filler) for filler in fillers])
        filler_ratio = filler_count / total_words if total_words > 0 else 0
        
        # 3. Sentence Coherence Analysis
        # Check for sentence structure variety
        sentence_lengths = [len(s.split()) for s in sentences]
        sentence_variety = np.std(sentence_lengths) / np.mean(sentence_lengths) if sentence_lengths and np.mean(sentence_lengths) > 0 else 0
        
        # Transition words (coherence indicators)
        transition_words = ['however', 'therefore', 'furthermore', 'moreover', 'consequently', 
                           'additionally', 'meanwhile', 'subsequently', 'thus', 'hence']
        transition_count = sum([words.count(tw) for tw in transition_words])
        transition_ratio = transition_count / len(sentences) if sentences else 0
        
        # 4. Content Quality Analysis
        # Technical/academic word indicators (longer words, specific patterns)
        long_words = [w for w in words if len(w) > 6]
        technical_word_ratio = len(long_words) / total_words if total_words > 0 else 0
        
        # Question usage (engagement indicator)
        question_count = full_text.count('?')
        question_ratio = question_count / len(sentences) if sentences else 0
        
        # Repetition detection (repeated phrases)
        bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
        bigram_freq = Counter(bigrams)
        repeated_bigrams = sum([1 for count in bigram_freq.values() if count > 3])
        repetition_score = 1 - (repeated_bigrams / len(bigrams)) if bigrams else 1
        
        nlp_features = {
            'vocabulary_richness': round(vocabulary_richness, 3),
            'lexical_diversity': round(lexical_diversity, 3),
            'avg_word_length': round(avg_word_length, 2),
            'unique_words': len(unique_words),
            'total_words': total_words,
            'fluency': {
                'avg_sentence_length': round(avg_sentence_length, 2),
                'sentence_count': len(sentences),
                'filler_count': filler_count,
                'filler_ratio': round(filler_ratio, 3)
            },
            'coherence': {
                'sentence_variety': round(sentence_variety, 3),
                'transition_word_count': transition_count,
                'transition_ratio': round(transition_ratio, 3)
            },
            'content_quality': {
                'technical_word_ratio': round(technical_word_ratio, 3),
                'question_count': question_count,
                'question_ratio': round(question_ratio, 3),
                'repetition_score': round(repetition_score, 3)
            }
        }
        
        print("NLP analysis complete")
        return nlp_features
    
    def calculate_scores(self, speech_metrics: Dict, nlp_features: Dict) -> Dict:
        """
        Calculate objective verbal-communication scores
        
        Args:
            speech_metrics: Speech quality metrics
            nlp_features: NLP analysis features
            
        Returns:
            Dictionary with scores (0-100 scale)
        """
        print("Calculating communication scores...")
        
        scores = {}
        
        # Speaking Rate Score (optimal range: 150-180 WPM)
        speaking_rate = speech_metrics['speaking_rate_wpm']
        if 150 <= speaking_rate <= 180:
            rate_score = 100
        elif 120 <= speaking_rate < 150 or 180 < speaking_rate <= 200:
            rate_score = 80
        elif 100 <= speaking_rate < 120 or 200 < speaking_rate <= 220:
            rate_score = 60
        else:
            rate_score = max(0, 100 - abs(speaking_rate - 165) * 2)
        scores['speaking_rate_score'] = round(rate_score, 1)
        
        # Pause Management Score (optimal pause ratio: 0.1-0.2)
        pause_ratio = speech_metrics['pause_ratio']
        if 0.1 <= pause_ratio <= 0.2:
            pause_score = 100
        elif 0.05 <= pause_ratio < 0.1 or 0.2 < pause_ratio <= 0.3:
            pause_score = 75
        else:
            pause_score = max(0, 100 - abs(pause_ratio - 0.15) * 400)
        scores['pause_management_score'] = round(pause_score, 1)
        
        # Clarity Score (from clarity metric)
        clarity_score = speech_metrics['clarity_score'] * 100
        scores['clarity_score'] = round(clarity_score, 1)
        
        # Vocabulary Richness Score
        vocab_richness = nlp_features['vocabulary_richness']
        vocab_score = min(100, vocab_richness * 200)  # Scale to 0-100
        scores['vocabulary_score'] = round(vocab_score, 1)
        
        # Fluency Score (based on sentence structure and fillers)
        avg_sent_len = nlp_features['fluency']['avg_sentence_length']
        filler_ratio = nlp_features['fluency']['filler_ratio']
        
        # Optimal sentence length: 15-25 words
        if 15 <= avg_sent_len <= 25:
            sent_score = 100
        else:
            sent_score = max(0, 100 - abs(avg_sent_len - 20) * 3)
        
        # Penalize excessive fillers
        filler_penalty = min(30, filler_ratio * 1000)
        fluency_score = (sent_score * 0.7) + ((100 - filler_penalty) * 0.3)
        scores['fluency_score'] = round(fluency_score, 1)
        
        # Coherence Score
        transition_ratio = nlp_features['coherence']['transition_ratio']
        sentence_variety = nlp_features['coherence']['sentence_variety']
        
        transition_score = min(100, transition_ratio * 50)
        variety_score = min(100, sentence_variety * 100)
        coherence_score = (transition_score * 0.6) + (variety_score * 0.4)
        scores['coherence_score'] = round(coherence_score, 1)
        
        # Content Quality Score
        tech_word_ratio = nlp_features['content_quality']['technical_word_ratio']
        question_ratio = nlp_features['content_quality']['question_ratio']
        repetition_score = nlp_features['content_quality']['repetition_score']
        
        tech_score = min(100, tech_word_ratio * 300)
        question_score = min(100, question_ratio * 200)
        content_score = (tech_score * 0.4) + (question_score * 0.3) + (repetition_score * 100 * 0.3)
        scores['content_quality_score'] = round(content_score, 1)
        
        # Overall Communication Score (weighted average)
        overall_score = (
            scores['speaking_rate_score'] * 0.15 +
            scores['pause_management_score'] * 0.15 +
            scores['clarity_score'] * 0.15 +
            scores['vocabulary_score'] * 0.15 +
            scores['fluency_score'] * 0.20 +
            scores['coherence_score'] * 0.10 +
            scores['content_quality_score'] * 0.10
        )
        scores['overall_score'] = round(overall_score, 1)
        
        print("Scores calculated successfully")
        return scores
    
    def generate_feedback(self, speech_metrics: Dict, nlp_features: Dict, scores: Dict) -> List[str]:
        """
        Generate structured feedback based on analysis
        
        Args:
            speech_metrics: Speech quality metrics
            nlp_features: NLP analysis features
            scores: Calculated scores
            
        Returns:
            List of feedback strings
        """
        feedback = []
        
        # Speaking Rate Feedback
        rate = speech_metrics['speaking_rate_wpm']
        if rate < 120:
            feedback.append("⚠️ Speaking rate is too slow. Aim for 150-180 words per minute to maintain engagement.")
        elif rate > 200:
            feedback.append("⚠️ Speaking rate is too fast. Slow down to 150-180 words per minute for better comprehension.")
        else:
            feedback.append("✅ Speaking rate is appropriate for effective communication.")
        
        # Pause Management Feedback
        pause_ratio = speech_metrics['pause_ratio']
        if pause_ratio < 0.1:
            feedback.append("⚠️ Consider adding more strategic pauses to allow students to process information.")
        elif pause_ratio > 0.3:
            feedback.append("⚠️ Too many pauses may disrupt flow. Aim for 10-20% pause time.")
        else:
            feedback.append("✅ Pause management is effective for maintaining engagement.")
        
        # Clarity Feedback
        clarity = scores['clarity_score']
        if clarity < 70:
            feedback.append("⚠️ Work on improving speech clarity. Consider clearer articulation and pronunciation.")
        else:
            feedback.append("✅ Speech clarity is good.")
        
        # Vocabulary Feedback
        vocab_richness = nlp_features['vocabulary_richness']
        if vocab_richness < 0.3:
            feedback.append("⚠️ Vocabulary could be more diverse. Consider using a wider range of terms.")
        else:
            feedback.append("✅ Good vocabulary diversity and richness.")
        
        # Fluency Feedback
        filler_ratio = nlp_features['fluency']['filler_ratio']
        if filler_ratio > 0.05:
            feedback.append(f"⚠️ High use of filler words ({filler_ratio*100:.1f}%). Practice reducing 'um', 'uh', and similar fillers.")
        else:
            feedback.append("✅ Minimal use of filler words. Speech is fluent.")
        
        # Coherence Feedback
        transition_ratio = nlp_features['coherence']['transition_ratio']
        if transition_ratio < 0.1:
            feedback.append("⚠️ Use more transition words to improve logical flow and coherence.")
        else:
            feedback.append("✅ Good use of transition words for coherent presentation.")
        
        # Content Quality Feedback
        question_ratio = nlp_features['content_quality']['question_ratio']
        if question_ratio < 0.1:
            feedback.append("💡 Consider asking more questions to increase student engagement.")
        else:
            feedback.append("✅ Good use of questions to engage students.")
        
        repetition = nlp_features['content_quality']['repetition_score']
        if repetition < 0.7:
            feedback.append("⚠️ Some repetitive phrases detected. Vary your language for better engagement.")
        else:
            feedback.append("✅ Good variety in language with minimal repetition.")
        
        return feedback
    
    def analyze_lecture(self, audio_path: str) -> Dict:
        """
        Complete analysis pipeline for a lecture
        
        Args:
            audio_path: Path to audio/video file
            
        Returns:
            Complete analysis report dictionary
        """
        print("\n" + "="*60)
        print("Starting Lecture Speech Analysis")
        print("="*60 + "\n")
        
        # Step 1: Transcribe audio
        transcription = self.transcribe_audio(audio_path)
        
        # Step 2: Extract speech metrics
        speech_metrics = self.extract_speech_metrics(audio_path, transcription)
        
        # Step 3: Analyze NLP features
        nlp_features = self.analyze_nlp_features(transcription)
        
        # Step 4: Calculate scores
        scores = self.calculate_scores(speech_metrics, nlp_features)
        
        # Step 5: Generate feedback
        feedback = self.generate_feedback(speech_metrics, nlp_features, scores)
        
        # Compile complete report
        report = {
            'timestamp': datetime.now().isoformat(),
            'audio_file': os.path.basename(audio_path),
            'transcription': transcription['full_text'],
            'language': transcription['language'],
            'speech_metrics': speech_metrics,
            'nlp_features': nlp_features,
            'scores': scores,
            'feedback': feedback
        }
        
        print("\n" + "="*60)
        print("Analysis Complete!")
        print("="*60 + "\n")
        
        return report
    
    def save_report(self, report: Dict, output_path: str = None):
        """
        Save analysis report to JSON file
        
        Args:
            report: Analysis report dictionary
            output_path: Path to save report (optional)
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"lecture_analysis_report_{timestamp}.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"Report saved to: {output_path}")
        return output_path
    
    def print_summary(self, report: Dict):
        """
        Print a formatted summary of the analysis
        
        Args:
            report: Analysis report dictionary
        """
        print("\n" + "="*60)
        print("LECTURE SPEECH ANALYSIS SUMMARY")
        print("="*60)
        print(f"\nFile: {report['audio_file']}")
        print(f"Language: {report['language']}")
        print(f"Analysis Date: {report['timestamp']}")
        
        print("\n" + "-"*60)
        print("VERBAL COMMUNICATION SCORES")
        print("-"*60)
        scores = report['scores']
        print(f"Overall Score: {scores['overall_score']}/100")
        print(f"  Speaking Rate:      {scores['speaking_rate_score']}/100")
        print(f"  Pause Management:   {scores['pause_management_score']}/100")
        print(f"  Clarity:            {scores['clarity_score']}/100")
        print(f"  Vocabulary:         {scores['vocabulary_score']}/100")
        print(f"  Fluency:            {scores['fluency_score']}/100")
        print(f"  Coherence:          {scores['coherence_score']}/100")
        print(f"  Content Quality:    {scores['content_quality_score']}/100")
        
        print("\n" + "-"*60)
        print("KEY METRICS")
        print("-"*60)
        metrics = report['speech_metrics']
        print(f"Speaking Rate: {metrics['speaking_rate_wpm']} words/minute")
        print(f"Total Duration: {metrics['total_duration_seconds']:.1f} seconds")
        print(f"Word Count: {metrics['word_count']}")
        print(f"Pause Ratio: {metrics['pause_ratio']*100:.1f}%")
        
        print("\n" + "-"*60)
        print("FEEDBACK & RECOMMENDATIONS")
        print("-"*60)
        for i, item in enumerate(report['feedback'], 1):
            print(f"{i}. {item}")
        
        print("\n" + "="*60 + "\n")


def main():
    """Example usage of the LectureAnalyzer"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python lecture_analyzer.py <audio_file_path> [model_size]")
        print("Example: python lecture_analyzer.py lecture.mp4 base")
        print("\nModel sizes: tiny, base, small, medium, large")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    model_size = sys.argv[2] if len(sys.argv) > 2 else "base"
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found: {audio_path}")
        sys.exit(1)
    
    # Initialize analyzer
    analyzer = LectureAnalyzer(model_size=model_size)
    
    # Perform analysis
    report = analyzer.analyze_lecture(audio_path)
    
    # Print summary
    analyzer.print_summary(report)
    
    # Save report
    analyzer.save_report(report)


if __name__ == "__main__":
    main()

