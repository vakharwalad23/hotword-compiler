"""The names, the sentences and the recordings that the evaluation uses."""

import io
import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import soundfile
from huggingface_hub import hf_hub_download

from hotword_compiler.decode import Encoder, read_wav
from hotword_compiler.trie import FloatArray

DATA = Path(__file__).resolve().parent.parent / "data"

SPEECH_REPO = "hf-internal-testing/librispeech_asr_dummy"
SPEECH_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SPEECH_FILE = "clean/validation-00000-of-00001.parquet"

VOICE = "Rishi"
SENTENCES = (
    "We talked about {} this morning.",
    "Can you send me the notes on {} before lunch?",
    "{} is the first item on the list.",
)
TEST_NAMES = (
    *("Zerodha", "Bhavnagar", "Qwen", "Razorpay", "Nykaa", "Groww", "Swiggy", "Vadodara"),
    *("Coimbatore", "Thiruvananthapuram", "Kolhapur", "Ujjain", "Jamshedpur", "Meesho"),
    *("Kubernetes", "PostgreSQL", "Supabase", "Vercel", "Mistral", "Grafana"),
)
TUNING_NAMES = (
    *("Zomato", "Paytm", "Flipkart", "Rajkot", "Visakhapatnam", "Gorakhpur"),
    *("Terraform", "Redis", "Cloudflare", "Hasura"),
)
# Chosen before any run and used once, after every setting was fixed.
NEW_NAMES = (
    *("MariaDB", "WireGuard", "PostGIS", "MySQL", "ClickHouse", "GraphQL", "RabbitMQ"),
    *("FastAPI", "DuckDB", "GitLab", "OpenTelemetry", "PhonePe", "BigBasket", "Zepto"),
    *("Udaipur", "Kozhikode", "Tiruchirappalli", "Nashik", "Hubballi", "Belagavi"),
)
# Each sentence begins like one of the test names or new names.
LOOK_ALIKES = (
    "My sister said my school was closed.",
    "Click here to open the door.",
    "Post grades on the board before noon.",
    "Post gifts early if you want them to arrive on time.",
    "Maria did not come to the meeting.",
    "Wire the garden lights before it gets dark.",
    "Graph quality matters when you print the report.",
    "Rabbits must have fresh water every day.",
    "Fast apples roll down the hill.",
    "Duck down when you walk under the beam.",
    "Get labels for all the boxes in the kitchen.",
    "Open the telephone book and find the number.",
    "Phone people who have not replied yet.",
    "Big basketball games are on television tonight.",
    "Zip the bag before you leave the house.",
    "Zero data was lost when the power went out.",
    "Razor blades are in the second drawer.",
    "When the rain stops we can go outside.",
    "Grow tomatoes in a sunny corner.",
    "Swimming is good for your back.",
    "Coins buy very little these days.",
    "Cooper needs a new pair of shoes.",
    "Super basic tools are enough for this job.",
    "Verses from the song were printed on the wall.",
    "Mist rolled over the hills at dawn.",
    "Graph a line through these three points.",
    "Me and my brother share a room.",
    "Nice cars are parked along the street.",
    "Jam should be kept in the fridge.",
    "Bell towers can be seen from far away.",
)

# Made-up place names that lengthen the list without touching the test names.
PREFIXES = (
    *("Aman", "Badri", "Chandra", "Dev", "Durga", "Fateh", "Ganga", "Gopal", "Hari", "Indra"),
    *("Jagat", "Jai", "Kali", "Kanak", "Kesar", "Lakshmi", "Madan", "Mahi", "Mangal", "Moti"),
    *("Nanda", "Narayan", "Nila", "Padma", "Pratap", "Raghu", "Raja", "Ram", "Ratan", "Rudra"),
    *("Sagar", "Shanti", "Shiv", "Sita", "Soma", "Sultan", "Surya", "Tara", "Uday", "Vijay"),
)
SUFFIXES = (
    *("nagar", "pur", "garh", "abad", "ganj", "wadi", "kot", "gaon", "palli", "puram", "khed"),
    *("ghat", "tal", "sar", "halli", "guda", "vihar", "bagh", "mandi", "patnam", "dih", "khurd"),
    *("pet", "wara", "kheda"),
)


@dataclass(frozen=True)
class Clip:
    """Encoder frames of one recording and the text that was spoken."""

    frames: FloatArray
    text: str


def longer_list(count: int) -> list[str]:
    """Extend the test names to a list of the given length."""
    extra = [prefix + suffix for suffix in SUFFIXES for prefix in PREFIXES]
    return [*TEST_NAMES, *extra][:count]


def name_clips(names: Sequence[str], encoder: Encoder) -> list[Clip]:
    """Speak each name in every sentence."""
    texts = {
        f"{name}-{i}": sentence.format(name)
        for name in names
        for i, sentence in enumerate(SENTENCES)
    }
    return _spoken_clips(texts, encoder)


def look_alike_clips(encoder: Encoder) -> list[Clip]:
    """Speak the look-alike sentences."""
    return _spoken_clips({text.strip(".").replace(" ", "-"): text for text in LOOK_ALIKES}, encoder)


def _spoken_clips(texts: Mapping[str, str], encoder: Encoder) -> list[Clip]:
    """Speak each text with the macOS voice into a file with the given name."""
    folder = DATA / "synthetic" / VOICE
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}.wav" for name in texts]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(_speak, paths, texts.values()))
    return [
        Clip(encoder(read_wav(path)), text)
        for path, text in zip(paths, texts.values(), strict=True)
    ]


def _speak(path: Path, text: str) -> None:
    """Write one synthetic clip, unless it exists."""
    if not path.exists():
        command = ["say", "-v", VOICE, "--data-format=LEI16@16000", "-o", str(path), text]
        subprocess.run(command, check=True)


def ordinary_clips(encoder: Encoder) -> list[Clip]:
    """Load the 73 LibriSpeech clips."""
    path = hf_hub_download(
        SPEECH_REPO, SPEECH_FILE, repo_type="dataset", revision=SPEECH_REVISION, local_dir=DATA
    )
    rows = pq.read_table(path, columns=["audio", "text"]).to_pylist()
    sounds = [soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")[0] for row in rows]
    return [Clip(encoder(s), row["text"]) for s, row in zip(sounds, rows, strict=True)]


def local_clips(encoder: Encoder) -> list[Clip]:
    """Load private recordings listed in data/local/transcripts.txt as `file.wav<TAB>text`."""
    listing = DATA / "local" / "transcripts.txt"
    if not listing.exists():
        return []
    rows = [r.split("\t", 1) for r in listing.read_text(encoding="utf-8").splitlines() if r.strip()]
    return [Clip(encoder(read_wav(listing.parent / name)), text.strip()) for name, text in rows]
