"""Tests for the character vocabulary and LINKM v1 package writer/reader."""
import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from linker import CharVocab, LinkmError, next_char_windows, one_hot_row, read_linkm, write_linkm


class CharVocabTest(unittest.TestCase):
    def test_round_trip(self):
        vocab = CharVocab.from_text("abba cab")
        self.assertEqual(vocab.size, 4)
        ids = vocab.encode("abc")
        self.assertEqual(vocab.decode(ids), "abc")

    def test_unknown_character_rejected(self):
        vocab = CharVocab.from_text("ab")
        with self.assertRaises(ValueError):
            vocab.encode("c")

    def test_windows_and_one_hot(self):
        vocab = CharVocab.from_text("abcd")
        ids = vocab.encode("abcd")
        windows = list(next_char_windows(ids, 2))
        self.assertEqual(windows, [([0, 1], 2), ([1, 2], 3)])
        row = one_hot_row([0, 2], 4)
        self.assertEqual(row, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            one_hot_row([9], 4)

    def test_json_round_trip(self):
        vocab = CharVocab.from_text("xyz")
        self.assertEqual(CharVocab.loads(vocab.dumps()).chars, vocab.chars)


def _sample_package(tmp):
    layers = [
        {"operator": "linear", "input_width": 4, "output_width": 3, "weight": "hidden.weight", "bias": "hidden.bias"},
        {"operator": "tanh", "input_width": 3, "output_width": 3},
        {"operator": "linear", "input_width": 3, "output_width": 2, "weight": "output.weight", "bias": "output.bias"},
        {"operator": "softmax", "input_width": 2, "output_width": 2},
    ]
    tensors = {
        "hidden.weight": {"dtype": "F32", "shape": (4, 3), "data": [0.1 * (i + 1) for i in range(12)]},
        "hidden.bias": {"dtype": "F32", "shape": (1, 3), "data": [0.0, 0.5, -0.5]},
        "output.weight": {"dtype": "F32", "shape": (3, 2), "data": [-1.0, 2.0, 0.0, 0.25, 3.5, -2.5]},
        "output.bias": {"dtype": "F32", "shape": (1, 2), "data": [0.1, 0.2]},
    }
    path = os.path.join(tmp, "sample.linkm")
    write_linkm(
        path, "sample_mlp", layers, tensors,
        model_metadata={"producer": "linker-python-tests", "application": "unit-test"},
        training_metadata={"optimizer": "sgd", "learning_rate": "0.1"},
        extension_files={"extensions/notes.txt": b"passive data"},
    )
    return path, layers, tensors


class LinkmRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="linkm-test-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_write_read_round_trip(self):
        path, layers, tensors = _sample_package(self.tmp)
        loaded = read_linkm(path)
        self.assertEqual(loaded["model_name"], "sample_mlp")
        self.assertEqual(loaded["architecture"]["input_features"], 4)
        self.assertEqual(loaded["architecture"]["output_features"], 2)
        self.assertEqual(len(loaded["architecture"]["layers"]), 4)
        for name, spec in tensors.items():
            got = loaded["tensors"][name]
            self.assertEqual(got["shape"], list(spec["shape"]))
            self.assertEqual(got["dtype"], spec["dtype"])
            self.assertEqual(len(got["data"]), len(spec["data"]))
            # F32 round trip must be exact for representable values
            import struct as _struct
            for want, got_v in zip(spec["data"], got["data"]):
                self.assertEqual(_struct.pack("<f", want), _struct.pack("<f", got_v))

    def test_manifest_and_integrity_layout(self):
        path, _layers, _tensors = _sample_package(self.tmp)
        files = sorted(
            os.path.relpath(os.path.join(root, f), path).replace(os.sep, "/")
            for root, _dirs, fs in os.walk(path) for f in fs
        )
        self.assertIn("manifest.lm", files)
        self.assertIn("architecture.lm", files)
        self.assertIn("metadata/model.lm", files)
        self.assertIn("metadata/training.lm", files)
        self.assertIn("extensions/notes.txt", files)
        self.assertIn("integrity/sha256.lm", files)
        self.assertEqual(sum(1 for f in files if f.startswith("tensors/")), 4)

    def test_refuses_existing_destination(self):
        path, _layers, _tensors = _sample_package(self.tmp)
        with self.assertRaises(LinkmError):
            _sample_package(self.tmp)  # same path again

    def test_unknown_operator_rejected(self):
        layers = [{"operator": "attention", "input_width": 2, "output_width": 2}]
        with self.assertRaises(LinkmError):
            write_linkm(os.path.join(self.tmp, "bad.linkm"), "bad", layers, {},
                        model_metadata={})

    def test_weight_shape_rejected(self):
        layers = [{"operator": "linear", "input_width": 4, "output_width": 3,
                   "weight": "w"}]
        tensors = {"w": {"dtype": "F32", "shape": (3, 4), "data": [0.0] * 12}}
        with self.assertRaises(LinkmError):
            write_linkm(os.path.join(self.tmp, "bad.linkm"), "bad", layers, tensors,
                        model_metadata={})

    def test_non_finite_rejected(self):
        layers = [{"operator": "linear", "input_width": 1, "output_width": 1, "weight": "w"}]
        tensors = {"w": {"dtype": "F32", "shape": (1, 1), "data": [float("inf")]}}
        with self.assertRaises(LinkmError):
            write_linkm(os.path.join(self.tmp, "bad.linkm"), "bad", layers, tensors,
                        model_metadata={})

    def test_corrupted_payload_detected(self):
        path, _layers, _tensors = _sample_package(self.tmp)
        first_tensor = os.path.join(path, "tensors/00000001.lmt")
        blob = bytearray(open(first_tensor, "rb").read())
        blob[-1] ^= 0xFF
        open(first_tensor, "wb").write(bytes(blob))
        with self.assertRaises(LinkmError):
            read_linkm(path)

    def test_truncated_tensor_detected(self):
        path, _layers, _tensors = _sample_package(self.tmp)
        first_tensor = os.path.join(path, "tensors/00000001.lmt")
        blob = open(first_tensor, "rb").read()
        open(first_tensor, "wb").write(blob[:len(blob) - 8])
        with self.assertRaises(LinkmError):
            read_linkm(path)

    def test_bad_magic_detected(self):
        path, _layers, _tensors = _sample_package(self.tmp)
        first_tensor = os.path.join(path, "tensors/00000001.lmt")
        blob = bytearray(open(first_tensor, "rb").read())
        blob[0:8] = b"NOTMAGIC"
        open(first_tensor, "wb").write(bytes(blob))
        with self.assertRaises(LinkmError):
            read_linkm(path)

    def test_extra_file_rejected(self):
        path, _layers, _tensors = _sample_package(self.tmp)
        with open(os.path.join(path, "sneaky.txt"), "wb") as handle:
            handle.write(b"unindexed")
        with self.assertRaises(LinkmError):
            read_linkm(path)

    def test_lmt_header_layout(self):
        """Header fields must match the documented v1 binary layout."""
        path, _layers, _tensors = _sample_package(self.tmp)
        seen = {}
        for ordinal in range(1, 5):
            with open(os.path.join(path, f"tensors/{ordinal:08d}.lmt"), "rb") as handle:
                blob = handle.read()
            magic, header_size, major, minor, dtype_id, rank, flags, name_len, payload_len = \
                struct.unpack_from("<8sHHHBBIIQ", blob, 0)
            self.assertEqual(magic, b"LINKMTN\x00")
            self.assertEqual(header_size, 128)
            self.assertEqual((major, minor), (1, 0))
            self.assertEqual((dtype_id, rank, flags), (1, 2, 0))
            name = blob[128:128 + name_len].decode("ascii")
            dims = struct.unpack_from("<8Q", blob, 32)
            self.assertEqual(len(blob), 128 + name_len + payload_len)
            seen[name] = (dims[:rank], payload_len)
        # tensors are written in sorted-name order; hidden.bias is ordinal 1
        self.assertEqual(seen["hidden.bias"], ((1, 3), 3 * 4))
        self.assertEqual(seen["hidden.weight"], ((4, 3), 12 * 4))
        self.assertEqual(seen["output.bias"], ((1, 2), 2 * 4))
        self.assertEqual(seen["output.weight"], ((3, 2), 6 * 4))


if __name__ == "__main__":
    unittest.main()
