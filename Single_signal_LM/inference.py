import os
import argparse
import numpy as np
import tensorflow as tf

# Import your custom modules
import signal_gen
import dsp
from data_gen import normalize_waveforms

# Class mapping for readable outputs
CLASS_NAMES = {
    0: "Normal",
    1: "Sag",
    2: "Swell",
    3: "Interruption",
    4: "Harmonic Distortion",
    5: "Transient",
    6: "Flicker"
}

def main():
    parser = argparse.ArgumentParser(description="Run inference on a single generated PQ sample.")
    parser.add_argument("--model", type=str, default="pqm_model.keras", help="Path to the trained model.")
    parser.add_argument("--target_class", type=int, default=4, choices=range(7), 
                        help="The actual class ID to generate and test (0-6).")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found.")
        return

    # 1. Load the model
    print(f"Loading model '{args.model}'...")
    model = tf.keras.models.load_model(args.model)

    # 2. Generate a live sample
    print(f"\nGenerating live test sample for class: {CLASS_NAMES[args.target_class]}...")
    rng = np.random.default_rng()
    v_sig, i_sig = signal_gen.generate_sample(args.target_class, rng)

    # 3. Extract and normalize features
    X_full = dsp.extract_features(v_sig, i_sig)
    v_norm, i_norm = normalize_waveforms(v_sig, i_sig)

    # 4. Format for the 3-branch network (Adding batch dimension of 1)
    X_wave = np.stack([v_norm, i_norm], axis=-1)[np.newaxis, ...]  # Shape: (1, 500, 2)
    X_mag = X_full[28:56][np.newaxis, ...]                         # Shape: (1, 28)
    X_phase = np.concatenate([
        X_full[0:28], 
        X_full[56:214], 
        X_full[214:286]
    ], axis=0)[np.newaxis, ...]                                    # Shape: (1, 258)

    # 5. Run Inference
    print("Running inference...")
    predictions = model.predict([X_wave, X_mag, X_phase], verbose=0)
    
    # 6. Parse Results
    pred_class_id = np.argmax(predictions[0])
    confidence = predictions[0][pred_class_id] * 100

    print("\n--- Inference Results ---")
    print(f"Actual Class Input : {CLASS_NAMES[args.target_class]}")
    print(f"Predicted Class    : {CLASS_NAMES[pred_class_id]}")
    print(f"Confidence         : {confidence:.2f}%\n")
    
    # Show probabilities for all classes
    for i, prob in enumerate(predictions[0]):
        print(f"  {CLASS_NAMES[i]:<20}: {prob*100:>6.2f}%")

if __name__ == "__main__":
    main()