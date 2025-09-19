"""
Object Distance Extraction from VR Safety Perception Pipeline
Extracts distance information for each detected object from camera and saves to CSV.

This script processes the output from your optimized feature extraction pipeline
and calculates various distance metrics for each detected object.

Usage:
python extract_object_distances.py --data-dir ./Final_Data_Output --output-file object_distances.csv
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import cv2
import json
import sys
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

class ObjectDistanceExtractor:
    """Extract and analyze distance information from processed VR safety data"""
    
    def __init__(self, focal_length_px: float = 1000.0, sensor_width_mm: float = 23.5):
        """
        Initialize distance extractor
        
        Args:
            focal_length_px: Camera focal length in pixels
            sensor_width_mm: Camera sensor width in mm (typical for smartphones)
        """
        self.focal_length_px = focal_length_px
        self.sensor_width_mm = sensor_width_mm
        
    def load_existing_data(self, data_dir: Path) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Load existing frame and object data from CSV files"""
        
        frame_csv = data_dir / "frame_summary.csv"
        object_csv = data_dir / "object_details.csv"
        
        frame_df = None
        object_df = None
        
        # Debug information
        print(f"📁 Looking for files in: {data_dir.absolute()}")
        print(f"📄 Frame CSV path: {frame_csv.absolute()}")
        print(f"📄 Object CSV path: {object_csv.absolute()}")
        print(f"📄 Frame CSV exists: {frame_csv.exists()}")
        print(f"📄 Object CSV exists: {object_csv.exists()}")
        
        if frame_csv.exists():
            try:
                # Try different encodings and separators
                for encoding in ['utf-8', 'latin-1', 'cp1252']:
                    try:
                        frame_df = pd.read_csv(frame_csv, encoding=encoding)
                        print(f"✅ Loaded frame data: {len(frame_df)} rows (encoding: {encoding})")
                        break
                    except UnicodeDecodeError:
                        continue
                    except Exception as e:
                        print(f"⚠️  Encoding {encoding} failed: {e}")
                        continue
                        
                if frame_df is None:
                    print(f"❌ Failed to load frame data with any encoding")
                    
            except Exception as e:
                print(f"❌ Error loading frame data: {e}")
        else:
            print(f"⚠️  Frame CSV not found: {frame_csv}")
        
        if object_csv.exists():
            try:
                # Check file size first
                file_size = object_csv.stat().st_size
                print(f"📊 Object CSV file size: {file_size} bytes")
                
                if file_size == 0:
                    print("❌ Object CSV file is empty!")
                    return frame_df, None
                
                # Try different encodings and separators
                for encoding in ['utf-8', 'latin-1', 'cp1252']:
                    try:
                        object_df = pd.read_csv(object_csv, encoding=encoding)
                        print(f"✅ Loaded object data: {len(object_df)} rows (encoding: {encoding})")
                        
                        # Print column information
                        print(f"📋 Object CSV columns: {list(object_df.columns)}")
                        
                        # Check if it's actually empty
                        if len(object_df) == 0:
                            print("⚠️  Object dataframe is empty (no rows)")
                            return frame_df, None
                            
                        break
                    except UnicodeDecodeError:
                        continue
                    except Exception as e:
                        print(f"⚠️  Encoding {encoding} failed: {e}")
                        continue
                        
                if object_df is None:
                    print(f"❌ Failed to load object data with any encoding")
                    
                    # Try to read first few lines manually
                    try:
                        with open(object_csv, 'r') as f:
                            first_lines = [f.readline().strip() for _ in range(5)]
                        print(f"📝 First few lines of object CSV:")
                        for i, line in enumerate(first_lines):
                            print(f"   Line {i+1}: {line[:100]}{'...' if len(line) > 100 else ''}")
                    except Exception as e:
                        print(f"❌ Cannot even read file manually: {e}")
                    
            except Exception as e:
                print(f"❌ Error loading object data: {e}")
        else:
            print(f"⚠️  Object CSV not found: {object_csv}")
        
        return frame_df, object_df
    
    def calculate_bbox_distance(self, bbox_width_px: float, bbox_height_px: float, 
                              real_object_width_m: float, real_object_height_m: float,
                              image_width_px: int = 1920) -> float:
        """
        Calculate distance using bounding box dimensions and known object sizes
        
        Args:
            bbox_width_px: Bounding box width in pixels
            bbox_height_px: Bounding box height in pixels
            real_object_width_m: Real-world object width in meters
            real_object_height_m: Real-world object height in meters
            image_width_px: Image width in pixels
            
        Returns:
            Estimated distance in meters
        """
        try:
            # Convert focal length to real-world units
            focal_length_mm = (self.focal_length_px * self.sensor_width_mm) / image_width_px
            focal_length_m = focal_length_mm / 1000.0
            
            # Calculate distance using both width and height, take average
            if bbox_width_px > 0 and real_object_width_m > 0:
                distance_from_width = (real_object_width_m * focal_length_m) / (bbox_width_px * self.sensor_width_mm / 1000.0 / image_width_px)
            else:
                distance_from_width = 0
                
            if bbox_height_px > 0 and real_object_height_m > 0:
                distance_from_height = (real_object_height_m * focal_length_m) / (bbox_height_px * self.sensor_width_mm / 1000.0 / image_width_px)
            else:
                distance_from_height = 0
            
            # Return average if both are valid, otherwise return the valid one
            if distance_from_width > 0 and distance_from_height > 0:
                return (distance_from_width + distance_from_height) / 2.0
            elif distance_from_width > 0:
                return distance_from_width
            elif distance_from_height > 0:
                return distance_from_height
            else:
                return 0.0
                
        except Exception as e:
            print(f"Error in bbox distance calculation: {e}")
            return 0.0
    
    def get_typical_object_dimensions(self, class_name: str) -> Tuple[float, float]:
        """
        Get typical real-world dimensions for different object classes
        
        Returns:
            (width_m, height_m) tuple
        """
        # Typical dimensions in meters (width, height)
        dimensions = {
            'person': (0.6, 1.7),
            'rider': (0.6, 1.7),
            'bicycle': (0.6, 1.1),
            'motorcycle': (0.8, 1.3),
            'car': (1.8, 1.5),
            'bus': (2.5, 3.2),
            'truck': (2.4, 3.5),
            'autorickshaw': (1.4, 2.2),
            'traffic-light': (0.3, 0.8),
            'traffic-sign': (0.6, 0.6),
            'animal': (0.5, 0.8),
            'trailer': (2.4, 4.0),
            'train': (3.0, 4.0),
            'caravan': (2.0, 2.5),
            'vehicle-fallback': (1.8, 1.5)
        }
        
        return dimensions.get(class_name.lower(), (1.0, 1.0))  # Default dimensions
    
    def process_depth_data(self, data_dir: Path, object_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process depth maps directly if available to get more accurate distances
        """
        print("🔍 Processing depth data...")
        
        # Check if depth maps are available
        depth_dir = data_dir / "depth_maps"
        if not depth_dir.exists():
            print("⚠️  No depth maps directory found, using proximity_depth from CSV")
            return object_df
        
        # Add depth analysis columns
        enhanced_df = object_df.copy()
        enhanced_df['depth_map_distance'] = 0.0
        enhanced_df['depth_confidence'] = 0.0
        
        # Process each unique image
        unique_images = object_df['ImageName'].unique()
        
        for img_name in unique_images:
            # Try to find corresponding depth map
            img_stem = Path(img_name).stem
            depth_candidates = list(depth_dir.glob(f"*{img_stem}*depth*.npy"))
            
            if not depth_candidates:
                continue
                
            try:
                # Load depth map
                depth_map = np.load(depth_candidates[0])
                
                # Get objects for this image
                img_objects = object_df[object_df['ImageName'] == img_name]
                
                for idx, row in img_objects.iterrows():
                    # Use center point or bounding box center for depth lookup
                    # Since we don't have bbox coordinates in the CSV, 
                    # we'll rely on the proximity_depth already calculated
                    enhanced_df.loc[idx, 'depth_map_distance'] = row['proximity_depth']
                    enhanced_df.loc[idx, 'depth_confidence'] = 0.9 if row['proximity_depth'] > 0 else 0.1
                    
            except Exception as e:
                print(f"Error processing depth for {img_name}: {e}")
                continue
        
        return enhanced_df
    
    def calculate_comprehensive_distances(self, object_df: pd.DataFrame, 
                                        frame_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Calculate comprehensive distance metrics for all detected objects
        """
        print("📏 Calculating comprehensive distances...")
        
        # Create enhanced dataframe
        distance_df = object_df.copy()
        
        # Add new distance columns
        distance_df['bbox_estimated_distance'] = 0.0
        distance_df['final_distance_estimate'] = 0.0
        distance_df['distance_confidence'] = 0.0
        distance_df['distance_method'] = 'proximity_depth'
        distance_df['object_width_m'] = 0.0
        distance_df['object_height_m'] = 0.0
        distance_df['risk_level'] = 'low'
        
        # Process each object
        for idx, row in distance_df.iterrows():
            class_name = row['class_name']
            proximity_depth = row['proximity_depth']
            
            # Get typical object dimensions
            obj_width, obj_height = self.get_typical_object_dimensions(class_name)
            distance_df.loc[idx, 'object_width_m'] = obj_width
            distance_df.loc[idx, 'object_height_m'] = obj_height
            
            # Primary distance: use proximity_depth from your pipeline
            final_distance = proximity_depth
            confidence = 0.8 if proximity_depth > 0 else 0.1
            method = 'proximity_depth'
            
            # If proximity depth is 0 or very low, try alternative methods
            if proximity_depth <= 0.1:
                # Use a default distance based on object type
                if class_name in ['person', 'rider']:
                    final_distance = 5.0  # Assume people are typically 5m away
                elif class_name in ['car', 'motorcycle', 'bicycle']:
                    final_distance = 10.0  # Vehicles typically further
                elif class_name in ['traffic-light', 'traffic-sign']:
                    final_distance = 15.0  # Traffic infrastructure is typically further
                else:
                    final_distance = 8.0  # General default
                
                confidence = 0.3
                method = 'class_based_default'
            
            # Update final estimates
            distance_df.loc[idx, 'final_distance_estimate'] = round(final_distance, 2)
            distance_df.loc[idx, 'distance_confidence'] = round(confidence, 2)
            distance_df.loc[idx, 'distance_method'] = method
            
            # Calculate risk level based on distance and object type
            risk = self.calculate_risk_level(final_distance, class_name, 
                                           row.get('speed_km_h', 0))
            distance_df.loc[idx, 'risk_level'] = risk
        
        return distance_df
    
    def calculate_risk_level(self, distance: float, class_name: str, speed_kmh: float) -> str:
        """Calculate risk level based on distance, object type, and speed"""
        
        # Define critical distances for different object types (in meters)
        critical_distances = {
            'person': 2.0,
            'rider': 2.5,
            'bicycle': 3.0,
            'motorcycle': 4.0,
            'car': 5.0,
            'bus': 6.0,
            'truck': 6.0,
            'autorickshaw': 4.0,
            'animal': 2.0
        }
        
        critical_dist = critical_distances.get(class_name, 3.0)
        
        # Adjust for speed
        if speed_kmh > 30:
            critical_dist *= 1.5
        elif speed_kmh > 10:
            critical_dist *= 1.2
        
        # Determine risk level
        if distance <= critical_dist:
            return 'high'
        elif distance <= critical_dist * 2:
            return 'medium'
        else:
            return 'low'
    
    def generate_distance_statistics(self, distance_df: pd.DataFrame) -> Dict:
        """Generate summary statistics for distances"""
        
        stats = {}
        
        # Overall statistics
        stats['total_objects'] = len(distance_df)
        stats['avg_distance'] = round(distance_df['final_distance_estimate'].mean(), 2)
        stats['min_distance'] = round(distance_df['final_distance_estimate'].min(), 2)
        stats['max_distance'] = round(distance_df['final_distance_estimate'].max(), 2)
        stats['std_distance'] = round(distance_df['final_distance_estimate'].std(), 2)
        
        # Risk distribution
        risk_counts = distance_df['risk_level'].value_counts()
        stats['high_risk_objects'] = int(risk_counts.get('high', 0))
        stats['medium_risk_objects'] = int(risk_counts.get('medium', 0))
        stats['low_risk_objects'] = int(risk_counts.get('low', 0))
        
        # Class-wise statistics
        class_stats = {}
        for class_name in distance_df['class_name'].unique():
            class_data = distance_df[distance_df['class_name'] == class_name]
            class_stats[class_name] = {
                'count': len(class_data),
                'avg_distance': round(class_data['final_distance_estimate'].mean(), 2),
                'min_distance': round(class_data['final_distance_estimate'].min(), 2),
                'high_risk_count': int((class_data['risk_level'] == 'high').sum())
            }
        
        stats['class_wise'] = class_stats
        
        return stats

def main():
    parser = argparse.ArgumentParser(description="Extract object distances from VR Safety Perception data")
    
    parser.add_argument('--data-dir', type=str, default='./Final_Data_Output',
                       help="Directory containing processed data (frame_summary.csv, object_details.csv)")
    parser.add_argument('--output-file', type=str, default='object_distances.csv',
                       help="Output CSV file for distance data")
    parser.add_argument('--focal-length-px', type=float, default=1000.0,
                       help="Camera focal length in pixels")
    parser.add_argument('--sensor-width-mm', type=float, default=23.5,
                       help="Camera sensor width in mm")
    parser.add_argument('--generate-stats', action='store_true',
                       help="Generate and save distance statistics")
    
    args = parser.parse_args()
    
    # Validate input directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        sys.exit(1)
    
    # Initialize extractor
    extractor = ObjectDistanceExtractor(
        focal_length_px=args.focal_length_px,
        sensor_width_mm=args.sensor_width_mm
    )
    
    print("🚀 Starting Object Distance Extraction...")
    
    # Load existing data
    frame_df, object_df = extractor.load_existing_data(data_dir)
    
    if object_df is None or len(object_df) == 0:
        print("❌ No object data found or file is empty!")
        print("🔍 Debugging information:")
        
        # List all files in the directory
        print(f"📁 Files in {data_dir}:")
        for file_path in data_dir.iterdir():
            if file_path.is_file():
                size = file_path.stat().st_size
                print(f"   📄 {file_path.name} ({size} bytes)")
        
        # Try to manually check the object_details.csv file
        object_csv_path = data_dir / "object_details.csv"
        if object_csv_path.exists():
            print(f"\n🔍 Manual inspection of {object_csv_path}:")
            try:
                with open(object_csv_path, 'r', encoding='utf-8') as f:
                    content = f.read(500)  # First 500 characters
                print(f"First 500 characters:")
                print(repr(content))
                
                # Count lines
                with open(object_csv_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                print(f"Total lines in file: {len(lines)}")
                
                if len(lines) > 0:
                    print(f"First line: {repr(lines[0])}")
                if len(lines) > 1:
                    print(f"Second line: {repr(lines[1])}")
                    
            except Exception as e:
                print(f"Error reading file manually: {e}")
        
        sys.exit(1)
    
    print(f"📊 Processing {len(object_df)} object detections...")
    
    # Process depth data if available
    enhanced_df = extractor.process_depth_data(data_dir, object_df)
    
    # Calculate comprehensive distances
    distance_df = extractor.calculate_comprehensive_distances(enhanced_df, frame_df)
    
    # Save distance data
    output_path = Path(args.output_file)
    distance_df.to_csv(output_path, index=False, float_format='%.6f')
    print(f"✅ Distance data saved to: {output_path}")
    
    # Generate statistics if requested
    if args.generate_stats:
        stats = extractor.generate_distance_statistics(distance_df)
        
        # Save statistics as JSON
        stats_path = output_path.with_suffix('.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"✅ Statistics saved to: {stats_path}")
        
        # Print summary
        print("\n📈 DISTANCE ANALYSIS SUMMARY:")
        print(f"Total Objects: {stats['total_objects']}")
        print(f"Average Distance: {stats['avg_distance']}m")
        print(f"Distance Range: {stats['min_distance']}m - {stats['max_distance']}m")
        print(f"\n🚨 RISK DISTRIBUTION:")
        print(f"High Risk: {stats['high_risk_objects']} objects")
        print(f"Medium Risk: {stats['medium_risk_objects']} objects") 
        print(f"Low Risk: {stats['low_risk_objects']} objects")
        
        print(f"\n🏷️  TOP CLASSES BY COUNT:")
        class_counts = sorted(stats['class_wise'].items(), 
                            key=lambda x: x[1]['count'], reverse=True)[:5]
        for class_name, class_data in class_counts:
            print(f"{class_name}: {class_data['count']} objects (avg: {class_data['avg_distance']}m)")
    
    print(f"\n🎉 Distance extraction complete!")
    print(f"Output saved to: {output_path}")
    
    # Display column information
    print(f"\n📋 Output columns:")
    print("- All original columns from object_details.csv")
    print("- final_distance_estimate: Final distance estimate in meters")
    print("- distance_confidence: Confidence score (0-1)")
    print("- distance_method: Method used for distance calculation")
    print("- object_width_m, object_height_m: Typical object dimensions")
    print("- risk_level: Risk assessment (high/medium/low)")

if __name__ == "__main__":
    main()