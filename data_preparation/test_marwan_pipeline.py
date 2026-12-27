"""Lightweight contract test for Marwan's JSON output; no model download required."""
import json
import unittest
from unittest.mock import patch

from marwan_pipeline import process_message


class MarwanPipelineContractTest(unittest.TestCase):
    @patch("marwan_pipeline.predict_request")
    def test_returns_json_serializable_integrated_result(self, predict_request):
        predict_request.return_value = {
            "normalized_text": "عايز احجز تذكرة",
            "intent_result": {"intent": "Booking", "scores": {"Booking": 0.8}, "score_type": "decision_margin_not_probability"},
            "entities": [{"type": "PRODUCT", "value": "تذكرة", "start": 2, "end": 3}],
            "slot_filling": {
                "slots": {"product": "تذكرة"}, "raw_slots": {"product": "تذكرة"},
                "missing_fields": [], "unresolved_values": [], "conflicts": [],
                "follow_up_questions": [], "ready": True,
            },
        }
        result = process_message("عايز احجز تذكرة", domain="Transportation", reference_date="2026-12-26")
        self.assertEqual(result["intent"], "Booking")
        self.assertEqual(result["slots"]["product"], "تذكرة")
        self.assertTrue(result["ready"])
        json.dumps(result, ensure_ascii=False)
        predict_request.assert_called_once()

    def test_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            process_message("   ")


if __name__ == "__main__":
    unittest.main()
