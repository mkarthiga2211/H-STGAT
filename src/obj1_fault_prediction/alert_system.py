from collections import deque
import numpy as np
from dataclasses import dataclass
from typing import List

@dataclass
class Alert:
    bus_id: int
    timestamp: str
    probability: float
    risk_level: str
    time_to_failure: float = None # Estimated hours

class EarlyWarningSystem:
    """
    Real-time alert processor for H-STGAT probability streams.
    Implements persistence logic to reduce false positives.
    """
    def __init__(self, threshold=0.75, persistence=3):
        self.threshold = threshold
        self.persistence = persistence
        
        # Buffer to store history of probabilities for each bus
        # Dict[bus_id, deque]
        self.history_buffer = {}
        
    def get_risk_level(self, prob):
        if prob > 0.9: return "CRITICAL"
        if prob > 0.75: return "HIGH"
        if prob > 0.5: return "MODERATE"
        return "LOW"

    def process_stream(self, node_probabilities, bus_ids, current_time) -> List[Alert]:
        """
        Process a new batch of predictions for a specific timestamp.
        
        Args:
            node_probabilities (list/array): Probabilities for each bus.
            bus_ids (list): Corresponding Bus IDs.
            current_time (str): ISO timestamp.
            
        Returns:
            List[Alert]: Generated alerts.
        """
        generated_alerts = []
        
        for bus, prob in zip(bus_ids, node_probabilities):
            # Initialize buffer if new bus
            if bus not in self.history_buffer:
                self.history_buffer[bus] = deque(maxlen=self.persistence)
                
            # Add new probability
            self.history_buffer[bus].append(prob)
            
            # Application of Persistence Logic
            # Only trigger if we have enough history AND all recent probs > threshold
            if len(self.history_buffer[bus]) == self.persistence:
                if all(p > self.threshold for p in self.history_buffer[bus]):
                    
                    alert = Alert(
                        bus_id=bus,
                        timestamp=current_time,
                        probability=round(prob, 4),
                        risk_level=self.get_risk_level(prob)
                    )
                    generated_alerts.append(alert)
                    
        return generated_alerts

    def calculate_lead_time(self, alert_time, actual_failure_time):
        """
        Utility to calculate Time-to-Failure (Lead Time).
        Input formats should be datetime objects or compatible strings.
        """
        # Placeholder logic
        # lead_hrs = (actual_failure_time - alert_time).total_seconds() / 3600
        return 0.0

if __name__ == "__main__":
    # Test
    ews = EarlyWarningSystem(threshold=0.8, persistence=2)
    
    # Mock Stream
    # Bus 101 triggers alert after 2 steps > 0.8
    stream_1 = ([0.85, 0.4], [101, 102], "12:00")
    stream_2 = ([0.92, 0.6], [101, 102], "12:05")
    
    alerts_1 = ews.process_stream(*stream_1)
    print(f"Time 1 Alerts: {len(alerts_1)}") # Should be 0 (Persistence=2)
    
    alerts_2 = ews.process_stream(*stream_2)
    print(f"Time 2 Alerts: {len(alerts_2)}") # Should be 1 (Bus 101)
    if alerts_2:
        print(f"Alert: {alerts_2[0]}")
