# train_vr_safety.py - Optimized for VR Safety Perception (Residential, Coastlines, Highways)
import argparse
import os
import yaml
import torch
from ultralytics import YOLO
from pathlib import Path
import json

def parse_args():
    parser = argparse.ArgumentParser(description="VR Safety Perception YOLO Training - Multi-Environment")
    
    # Model and data
    parser.add_argument('--model', type=str, default='yolov8x-seg.pt', 
                       help='YOLOv8x for complex multi-environment perception (use yolov8l-seg.pt for lighter model)')
    parser.add_argument('--data', type=str, default='master_yolo_dataset/data.yaml', 
                       help='Path to data.yaml')
    
    # Training parameters - optimized for lighter resource usage
    parser.add_argument('--epochs', type=int, default=100, 
                       help='Fewer epochs for initial testing')
    parser.add_argument('--batch', type=int, default=2, 
                       help='Smaller batch size for 16GB GPU')
    parser.add_argument('--imgsz', type=int, default=640, 
                       help='Lower resolution to reduce memory usage')
    parser.add_argument('--workers', type=int, default=4, 
                       help='Fewer dataloader workers to reduce CPU load')
    parser.add_argument('--patience', type=int, default=50, 
                       help='Lower patience for faster early stopping')
    
    # Advanced training options
    parser.add_argument('--name', type=str, default='yolov8x_vr_safety_perception', 
                       help='Training run name')
    parser.add_argument('--cache', action='store_true', default=False,
                       help='Disable cache to save memory (enable if disk space allows)')
    parser.add_argument('--save_period', type=int, default=20,
                       help='Save checkpoint every N epochs')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    
    # Multi-environment specific
    parser.add_argument('--multi_scale', action='store_true', default=True,
                       help='Multi-scale training for varied environments')
    parser.add_argument('--close_mosaic', type=int, default=10,
                       help='Disable mosaic in last N epochs for fine-tuning')
    
    # Optimization parameters
    parser.add_argument('--optimizer', type=str, default='AdamW',
                       choices=['SGD', 'Adam', 'AdamW'], help='Optimizer choice')
    parser.add_argument('--lr0', type=float, default=0.001,
                       help='Slightly higher learning rate for smaller model')
    parser.add_argument('--lrf', type=float, default=0.01,
                       help='Final learning rate factor')
    parser.add_argument('--warmup_epochs', type=float, default=3.0,
                       help='Shorter warmup for faster convergence')
    parser.add_argument('--warmup_momentum', type=float, default=0.8,
                       help='Warmup momentum')
    parser.add_argument('--warmup_bias_lr', type=float, default=0.1,
                       help='Warmup bias learning rate')
    
    return parser.parse_args()

def create_vr_safety_training_config():
    """Create enhanced training configuration for VR safety perception across diverse environments"""
    return {
        # Data augmentation - tuned for diverse environments
        'hsv_h': 0.015,      # Reduced hue variation to lighten processing
        'hsv_s': 0.6,        # Reduced saturation changes
        'hsv_v': 0.4,        # Reduced value variation
        'degrees': 10.0,     # Reduced rotation for lighter augmentation
        'translate': 0.1,    # Reduced translation
        'scale': 0.5,        # Reduced scale variation
        'shear': 2.0,        # Reduced shear
        'perspective': 0.0002, # Reduced perspective changes
        'flipud': 0.0,       # No vertical flip (gravity consistency)
        'fliplr': 0.5,       # Horizontal flip OK
        'mosaic': 0.8,       # Slightly reduced mosaic to save memory
        'mixup': 0.1,        # Reduced mixup
        'copy_paste': 0.1,   # Reduced copy-paste
        'erasing': 0.3,      # Reduced random erasing
        
        # Loss function weights - optimized for safety perception
        'box': 7.5,          # Slightly reduced box weight
        'cls': 0.5,          # Reduced classification weight
        'dfl': 1.5,          # Reduced distribution focal loss weight
        
        # Multi-environment specific settings
        'momentum': 0.937,   # SGD momentum
        'weight_decay': 0.0005, # Weight decay for regularization
        
        # Validation and monitoring
        'val': True,         # Validate during training
        'plots': True,       # Save training plots
        'save_json': True,   # Save results as JSON
        'verbose': True,     # Verbose output
        'deterministic': False, # Allow non-deterministic for speed
    }

def setup_vr_gpu_optimization():
    """Optimize GPU settings for VR perception training"""
    if torch.cuda.is_available():
        # Enable mixed precision and optimization for complex scenes
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # Memory optimization for high-resolution VR training
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,roundup_power2_divisions:16'
        
        # Clear GPU cache
        torch.cuda.empty_cache()
        
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"🎮 VR Training GPU: {torch.cuda.get_device_name(0)}")
        print(f"🧠 GPU Memory: {gpu_props.total_memory / 1024**3:.1f} GB")
        print(f"⚡ CUDA Cores: {gpu_props.multi_processor_count}")
        print(f"🔧 CUDA Version: {torch.version.cuda}")
        print(f"🚀 Mixed Precision: Enabled")
    else:
        print("❌ CUDA not available! VR perception training requires GPU acceleration.")
        return False
    return True

def validate_vr_dataset(data_path):
    """Validate dataset for VR safety perception"""
    if not os.path.exists(data_path):
        print(f"❌ Dataset file not found: {data_path}")
        return False
        
    try:
        with open(data_path, 'r') as f:
            data_config = yaml.safe_load(f)
            
        required_keys = ['train', 'val', 'nc', 'names']
        for key in required_keys:
            if key not in data_config:
                print(f"❌ Missing '{key}' in data.yaml")
                return False
                
        print(f"📊 Dataset Classes: {data_config['nc']}")
        print(f"🏷️  Class Names: {data_config['names']}")
        
        # Check for VR safety-relevant classes across environments
        vr_safety_classes = {
            'vehicles': ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'vehicle'],
            'people': ['person', 'pedestrian', 'people', 'human'],
            'infrastructure': ['road', 'sidewalk', 'building', 'fence', 'wall'],
            'safety_objects': ['traffic light', 'stop sign', 'warning sign', 'barrier'],
            'environment': ['tree', 'pole', 'water', 'grass', 'sky'],
            'coastal': ['boat', 'pier', 'beach', 'water', 'rocks'],
            'residential': ['house', 'driveway', 'mailbox', 'garden'],
            'highway': ['guardrail', 'overpass', 'lane marking', 'highway sign']
        }
        
        detected_categories = {}
        class_names_lower = [name.lower() for name in data_config['names']]
        
        for category, keywords in vr_safety_classes.items():
            matches = []
            for keyword in keywords:
                matches.extend([cls for cls in class_names_lower if keyword in cls])
            if matches:
                detected_categories[category] = list(set(matches))
        
        print(f"\n🎯 VR Safety Categories Detected:")
        for category, classes in detected_categories.items():
            print(f"  {category.upper()}: {classes}")
            
        if not detected_categories:
            print("⚠️  WARNING: No standard VR safety classes detected!")
            print("   Make sure your labels include relevant objects for VR safety perception.")
        else:
            print(f"✅ Found {len(detected_categories)} VR safety categories!")
            
        return True
        
    except Exception as e:
        print(f"❌ Failed to parse data.yaml: {e}")
        return False

def print_vr_training_tips():
    """Print VR-specific training recommendations"""
    print(f"\n🎮 VR SAFETY PERCEPTION TRAINING TIPS:")
    print("=" * 50)
    print("🏠 RESIDENTIAL AREAS:")
    print("  • Focus on pedestrians, pets, children")
    print("  • Driveways, sidewalks, residential vehicles")
    print("  • Low-speed scenarios, parking situations")
    
    print("\n🌊 COASTAL/WATERFRONT:")
    print("  • Water boundaries, piers, boats")
    print("  • Beach access, coastal roads")
    print("  • Weather variations, reflections")
    
    print("\n🛣️  HIGHWAYS:")
    print("  • High-speed vehicles, lane markings")
    print("  • Guardrails, overpasses, signs")
    print("  • Multiple lanes, merging scenarios")
    
    print("\n🎯 VR-SPECIFIC CONSIDERATIONS:")
    print("  • 360° field of view awareness")
    print("  • Depth perception accuracy")
    print("  • Motion prediction for safety")
    print("  • Multi-environment generalization")

def main():
    args = parse_args()
    
    print("=" * 70)
    print("🎮 VR SAFETY PERCEPTION - MULTI-ENVIRONMENT TRAINING")
    print("🏠 Residential • 🌊 Coastlines • 🛣️ Highways • 🏙️ Urban")
    print("=" * 70)
    
    # Display configuration
    print(f"\n📋 TRAINING CONFIGURATION:")
    print("-" * 40)
    for key, value in vars(args).items():
        print(f"{key:<20}: {value}")
    
    # Setup GPU optimization
    print(f"\n🚀 VR GPU OPTIMIZATION:")
    print("-" * 40)
    if not setup_vr_gpu_optimization():
        return
    
    # Validate dataset
    print(f"\n📊 VR DATASET VALIDATION:")
    print("-" * 40)
    if not validate_vr_dataset(args.data):
        print("❌ Dataset validation failed. Please fix the issues above.")
        return
    print("✅ VR dataset validation passed!")
    
    # Load model
    print(f"\n🤖 LOADING VR PERCEPTION MODEL: {args.model}")
    print("-" * 40)
    model = YOLO(args.model, verbose=True)
    
    # Get VR-optimized training configuration
    train_config = create_vr_safety_training_config()
    
    print(f"\n🎯 VR-OPTIMIZED TRAINING PARAMETERS:")
    print("-" * 40)
    for key, value in train_config.items():
        print(f"{key:<20}: {value}")
    
    # Print VR-specific tips
    print_vr_training_tips()
    
    print(f"\n🚀 STARTING VR SAFETY PERCEPTION TRAINING...")
    print("=" * 70)
    
    try:
        # Start VR-optimized training
        results = model.train(
            # Basic parameters
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            patience=args.patience,
            name=args.name,
            cache=args.cache,
            save_period=args.save_period,
            pretrained=args.pretrained,
            close_mosaic=args.close_mosaic,
            
            # Optimizer settings
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            warmup_epochs=args.warmup_epochs,
            warmup_momentum=args.warmup_momentum,
            warmup_bias_lr=args.warmup_bias_lr,
            
            # VR-enhanced parameters
            **train_config,
            
            # Advanced VR settings
            amp=True,           # Mixed precision for speed
            fraction=1.0,      # Use full dataset
            profile=False,     # Disable profiling
            freeze=None,       # Don't freeze layers
            multi_scale=args.multi_scale, # Multi-scale for VR
            overlap_mask=True, # Better segmentation
            mask_ratio=4,      # Mask downsample ratio
            dropout=0.0,       # Let model handle dropout
            rect=False,        # Don't use rectangular training for diversity
        )
        
        print("\n" + "=" * 70)
        print("🎉 VR SAFETY PERCEPTION TRAINING COMPLETED!")
        print("=" * 70)
        
        # Print results
        if results:
            print(f"\n📈 VR TRAINING RESULTS:")
            print(f"🎯 Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
            print(f"🎯 Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
            print(f"🎯 Best Segmentation mAP50: {results.results_dict.get('metrics/mAP50(M)', 'N/A')}")
            
        print(f"\n💾 VR Model Location:")
        print(f"📁 Training folder: runs/segment/{args.name}/")
        print(f"🏆 Best weights: runs/segment/{args.name}/weights/best.pt")
        print(f"📊 Training plots: runs/segment/{args.name}/")
        
    except Exception as e:
        print(f"\n❌ VR TRAINING FAILED: {e}")
        print("💡 VR Training Troubleshooting:")
        print("  • Reduce batch size: --batch 1")
        print("  • Lower resolution: --imgsz 416")
        print("  • Use smaller model: --model yolov8m-seg.pt")
        print("  • Check GPU memory with nvidia-smi")
        return
    
    print(f"\n🎮 VR DEPLOYMENT RECOMMENDATIONS:")
    print("-" * 40)
    print("✅ Use 'best.pt' for VR safety inference")
    print("📊 Analyze training curves for convergence")
    print("🎯 Test across all environments (residential/coastal/highway)")
    print("⚡ Consider model quantization for VR performance")
    print("🔄 Fine-tune on environment-specific data if needed")
    print("🧪 Validate with VR-specific metrics (depth, 360° coverage)")

if __name__ == '__main__':
    main()




    