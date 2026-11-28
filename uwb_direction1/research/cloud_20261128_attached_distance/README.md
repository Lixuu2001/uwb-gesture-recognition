# Attach a distance check to an existing UWB classifier

The host supplies one predicted class ID and one confidence-of-known value per clip. The module supplies a second score measuring how far the three-view signed echo lies from the host's training examples. Calibration aligns the two scores on known validation clips. At inference the combined score either releases the host prediction or returns `-1` for rejection. Use raw signed pulses in Left, Top, Right order before the host's own normalization. Training and calibration people must be disjoint from the test person.

```python
from gate import DistanceGate, descriptors

# Arrays here contain signed pulses with shape (batch, 3, 90, 189).
gate = DistanceGate(descriptors(known_training_raw))
gate.calibrate(original_validation_confidence, descriptors(known_validation_raw))
gate.save("distance_gate.npz")

# Existing classification pipeline supplies the original IDs and confidences.
labels = gate.predict(original_test_ids, original_test_confidence, test_raw)
```

For large training banks, compute descriptors in mini-batches and concatenate before constructing the gate. No gesture labels or other test clips are needed for an individual prediction. The `original_test_ids` in the example are host-predicted gesture IDs. To use the original MV-OSR Inspector, make the original project and this directory importable and provide the trained model, native inspector bank and known gesture IDs in classifier-column order. The adapter obtains both host outputs directly from the native implementation.

```python
from inspector_gate import InspectorWithDistance

wrapped = InspectorWithDistance(model, inspectors, cfg, known_gesture_ids,
                                DistanceGate.load("distance_gate.npz"), device)
native_labels = wrapped.predict(test_raw, enabled=False)
gated_labels = wrapped.predict(test_raw)
```

The off switch uses the original Inspector score with its own 95%-known-validation threshold. The fixed-tail experiment uses maximum softmax confidence computed from the archived original logits. Its archived eight-person score release plays no role here. [Protocol](PROTOCOL.md)
