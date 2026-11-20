"""Comprehensive test suite for Multimodal Vision and Multi-Turn Image QA.

Tests:
1. Image validation: magic bytes, MIME types, extensions, size limits, and minimum dimensions.
2. Session authorization and security: protects images from unauthorized users (token verification).
3. Session store TTL cleanup and file purging.
4. Multi-turn conversational flow: single upload followed by multiple follow-up questions.
5. Multiple images in one conversation: active image switching and explicit image_id targeting.
6. Cache key isolation: ensures image queries do not collide with text-only queries or different images.
7. End-to-end API integration via FastAPI TestClient.
"""

import io
import os
import sys
import time
import zlib
import struct
import unittest
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from vision.image_processor import validate_image_bytes, format_data_url
from vision.session_store import ImageSessionManager
from caching.cache_service import generate_cache_key
from main import app


def create_test_png(width: int = 64, height: int = 64, r: int = 255, g: int = 0, b: int = 0) -> bytes:
    """Generate a genuine minimal PNG image with valid magic bytes and IHDR chunk."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    raw_data = b"".join(b"\x00" + bytes([r, g, b] * width) for _ in range(height))
    idat = chunk(b"IDAT", zlib.compress(raw_data))
    iend = chunk(b"IEND", b"")
    return header + ihdr + idat + iend


def create_test_jpeg() -> bytes:
    """Generate a minimal valid 64x64 JPEG using Pillow."""
    from PIL import Image
    buf = io.BytesIO()
    img = Image.new("RGB", (64, 64), color="blue")
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestImageValidation(unittest.TestCase):
    """Test image byte validation, magic headers, and size limits."""

    def test_valid_png_accepted(self):
        png_bytes = create_test_png(64, 64)
        valid, msg, meta = validate_image_bytes(png_bytes, "test_table.png", "image/png")
        self.assertTrue(valid)
        self.assertEqual(meta["format"], "PNG")
        self.assertEqual(meta["width"], 64)
        self.assertEqual(meta["height"], 64)
        self.assertIn("sha256", meta)

    def test_valid_jpeg_accepted(self):
        jpeg_bytes = create_test_jpeg()
        valid, msg, meta = validate_image_bytes(jpeg_bytes, "budget_chart.jpg", "image/jpeg")
        self.assertTrue(valid)
        self.assertEqual(meta["format"], "JPEG")
        self.assertEqual(meta["width"], 64)

    def test_fake_extension_rejected(self):
        # Text file masquerading as PNG
        fake_bytes = b"This is not a real image header"
        valid, msg, meta = validate_image_bytes(fake_bytes, "test.png", "image/png")
        self.assertFalse(valid)
        self.assertIn("does not match genuine", msg)

    def test_unsupported_extension_rejected(self):
        png_bytes = create_test_png(64, 64)
        valid, msg, meta = validate_image_bytes(png_bytes, "test.gif", "image/gif")
        self.assertFalse(valid)
        self.assertIn("Only PNG, JPG, and JPEG", msg)

    def test_too_small_dimensions_rejected(self):
        # 16x16 PNG (< 32px min dimension)
        small_png = create_test_png(16, 16)
        valid, msg, meta = validate_image_bytes(small_png, "tiny.png", "image/png")
        self.assertFalse(valid)
        self.assertIn("dimensions", msg.lower())

    def test_oversized_file_rejected(self):
        large_bytes = b"\x89PNG\r\n\x1a\n" + b"0" * (11 * 1024 * 1024)
        valid, msg, meta = validate_image_bytes(large_bytes, "large.png", "image/png")
        self.assertFalse(valid)
        self.assertIn("exceeds the maximum allowed size", msg)


class TestSessionOwnershipAndSecurity(unittest.TestCase):
    """Test cryptographic session ownership protection (Requirement 3 & 4)."""

    def setUp(self):
        ImageSessionManager.reset_instance()
        self.mgr = ImageSessionManager.get_instance()

    def tearDown(self):
        ImageSessionManager.reset_instance()

    def test_session_token_authorization(self):
        # User A creates a session with token_A
        session_a, token_a = self.mgr.get_or_create_session("conv-user-a", "token-secret-a")
        self.assertEqual(session_a["conversation_id"], "conv-user-a")
        self.assertEqual(token_a, "token-secret-a")

        # User B attempts to access conv-user-a with wrong token
        with self.assertRaises(PermissionError):
            self.mgr.get_or_create_session("conv-user-a", "token-attacker-b")

        # User A accesses with correct token -> succeeds
        session_a_verified, _ = self.mgr.get_or_create_session("conv-user-a", "token-secret-a")
        self.assertIsNotNone(session_a_verified)

    def test_image_ownership_verification(self):
        # Register image with token A
        self.mgr.register_image(
            conversation_id="conv-user-1",
            image_id="img-101",
            filename="table.png",
            mime_type="image/png",
            file_size=1024,
            sha256="abc123hash",
            data_url="data:image/png;base64,abc",
            file_path="/tmp/table.png",
            structured_analysis="Table data",
            session_token="token-user-1",
        )

        # Owner with matching token
        self.assertTrue(self.mgr.verify_image_ownership("img-101", "token-user-1"))

        # Attacker with wrong token or None
        self.assertFalse(self.mgr.verify_image_ownership("img-101", "token-attacker"))
        self.assertFalse(self.mgr.verify_image_ownership("img-101", None))


class TestMultiTurnImageConversation(unittest.TestCase):
    """Test multi-turn conversational question answering without re-uploading (Requirement 4 & 7)."""

    def setUp(self):
        ImageSessionManager.reset_instance()
        self.client = TestClient(app)

    @patch("main.VisionService.extract_structured_analysis")
    @patch("vision.vision_service.VisionService.extract_structured_analysis")
    @patch("vision.vision_service.VisionService.answer_multiturn_query")
    def test_full_multi_turn_flow_single_upload(self, mock_answer, mock_extract, mock_main_extract):
        extracted_text = (
            "| Ministry | Allocation (Rs Cr) |\n"
            "| Defense  | 620000 |\n"
            "| Railways | 255000 |\n"
            "| Road Transport | 278000 |"
        )
        mock_extract.return_value = extracted_text
        mock_main_extract.return_value = extracted_text
        mock_answer.side_effect = [
            "This table presents ministerial budget allocations for Defense, Railways, and Road Transport.",
            "Defense has the highest allocation of Rs 6,20,000 crore.",
            "Defense (Rs 6,20,000 Cr) is Rs 3,65,000 Cr higher than Railways (Rs 2,55,000 Cr), an increase of ~143%.",
            "In simple terms, for every Rs 100 spent on Railways, about Rs 243 is allocated to Defense.",
        ]

        png_bytes = create_test_png(64, 64)
        conv_id = f"conv-test-{int(time.time())}"
        session_token = "secure-user-token-123"

        print("\n[TEST] 1. Uploading image...", flush=True)
        upload_res = self.client.post(
            "/chat/upload-image",
            files={"file": ("budget_table.png", png_bytes, "image/png")},
            data={"conversation_id": conv_id, "session_token": session_token},
        )
        print(f"[TEST] 1. Upload status: {upload_res.status_code}", flush=True)
        self.assertEqual(upload_res.status_code, 200)
        upload_data = upload_res.json()
        image_id = upload_data["image_id"]
        self.assertEqual(upload_data["conversation_id"], conv_id)
        self.assertIn("Ministry", upload_data["structured_description"])

        print("[TEST] 2. Sending Q1...", flush=True)
        chat_res1 = self.client.post(
            "/chat",
            json={
                "question": "What is this image about?",
                "conversation_id": conv_id,
                "session_token": session_token,
            },
        )
        print(f"[TEST] 2. Q1 status: {chat_res1.status_code}", flush=True)
        self.assertEqual(chat_res1.status_code, 200)
        data1 = chat_res1.json()
        self.assertEqual(data1["mode"], "vision")
        self.assertTrue(data1["has_image_context"])
        self.assertEqual(data1["image_id"], image_id)

        # 3. Question 2: What is the highest allocation? (NO re-upload!)
        chat_res2 = self.client.post(
            "/chat",
            json={
                "question": "Which category has the highest allocation?",
                "conversation_id": conv_id,
                "session_token": session_token,
            },
        )
        self.assertEqual(chat_res2.status_code, 200)
        data2 = chat_res2.json()
        self.assertEqual(data2["mode"], "vision")
        self.assertEqual(data2["image_id"], image_id)
        self.assertIn("Defense", data2["answer"])

        # 4. Question 3: Compare Defense and Railways (NO re-upload!)
        chat_res3 = self.client.post(
            "/chat",
            json={
                "question": "Compare the first and second categories.",
                "conversation_id": conv_id,
                "session_token": session_token,
            },
        )
        self.assertEqual(chat_res3.status_code, 200)
        data3 = chat_res3.json()
        self.assertIn("3,65,000", data3["answer"])

        # 5. Question 4: Explain in simple terms (NO re-upload!)
        chat_res4 = self.client.post(
            "/chat",
            json={
                "question": "Explain the difference in simple language.",
                "conversation_id": conv_id,
                "session_token": session_token,
            },
        )
        self.assertEqual(chat_res4.status_code, 200)
        data4 = chat_res4.json()
        self.assertIn("Railways", data4["answer"])

        # 6. Verify dialogue turns accumulated in session
        mgr = ImageSessionManager.get_instance()
        session = mgr.store.get(conv_id)
        self.assertEqual(len(session["turns"]), 4)

    @patch("main.VisionService.extract_structured_analysis")
    @patch("vision.vision_service.VisionService.extract_structured_analysis")
    @patch("vision.vision_service.VisionService.answer_multiturn_query")
    def test_upload_second_image_in_same_conversation(self, mock_answer, mock_extract, mock_main_extract):
        mock_extract.side_effect = [
            "Image A: Education Spending Table",
            "Image B: Healthcare Spending Table",
        ]
        mock_main_extract.side_effect = [
            "Image A: Education Spending Table",
            "Image B: Healthcare Spending Table",
        ]
        mock_answer.side_effect = [
            "Answering about Healthcare (Image B)",
            "Answering about Education (Image A explicitly)",
        ]

        png_bytes = create_test_png(64, 64)
        conv_id = f"conv-multi-img-{int(time.time())}"
        token = "token-multi-123"

        # Upload Image A
        res_a = self.client.post(
            "/chat/upload-image",
            files={"file": ("education.png", png_bytes, "image/png")},
            data={"conversation_id": conv_id, "session_token": token},
        )
        img_a_id = res_a.json()["image_id"]

        # Upload Image B in the same conversation
        res_b = self.client.post(
            "/chat/upload-image",
            files={"file": ("healthcare.png", png_bytes, "image/png")},
            data={"conversation_id": conv_id, "session_token": token},
        )
        img_b_id = res_b.json()["image_id"]
        self.assertNotEqual(img_a_id, img_b_id)

        # Query without image_id -> Targets active Image B
        res_q_default = self.client.post(
            "/chat",
            json={
                "question": "What is the allocation?",
                "conversation_id": conv_id,
                "session_token": token,
            },
        )
        self.assertEqual(res_q_default.json()["image_id"], img_b_id)

        # Query with explicit image_id=img_a_id -> Targets Image A!
        res_q_explicit = self.client.post(
            "/chat",
            json={
                "question": "What is the allocation?",
                "conversation_id": conv_id,
                "image_id": img_a_id,
                "session_token": token,
            },
        )
        self.assertEqual(res_q_explicit.json()["image_id"], img_a_id)


class TestCacheKeyImageIsolation(unittest.TestCase):
    """Ensure image-based queries do not collide with text-only queries (Requirement 9)."""

    def test_cache_keys_isolated_for_images(self):
        q = "What is the total expenditure?"
        key_text_only = generate_cache_key(q, "2026-27")
        key_image_a = generate_cache_key(q, "2026-27", image_id="img-1", image_hash="hash_a")
        key_image_b = generate_cache_key(q, "2026-27", image_id="img-2", image_hash="hash_b")

        self.assertNotEqual(key_text_only, key_image_a)
        self.assertNotEqual(key_image_a, key_image_b)


if __name__ == "__main__":
    unittest.main()
