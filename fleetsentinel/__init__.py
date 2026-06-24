"""FleetSentinel — model-drift monitoring across a fleet of deployed sites.

A contamination detector is deployed to 200 factories. As each site's input
distribution drifts from the reference the model was trained on, accuracy silently
decays. FleetSentinel scores drift on the detector's embeddings (PSI / KL / MMD),
raises alerts before quality is missed, and validates that drift predicts the
(unobservable in production) accuracy drop.
"""
__version__ = "0.1.0"
