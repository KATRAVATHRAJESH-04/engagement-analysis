import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import json

BASE = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai")
MANUAL_ZIP = Path(r"C:\Users\ASUS\Downloads\ami_public_manual_1.6.2.zip")
AUTO_ZIP   = Path(r"C:\Users\ASUS\Downloads\ami_public_auto_1.5.1.zip")

EXTRACT_DIR = BASE / "data" / "annotations" / "ami"
REPORTS_DIR = BASE / "reports"
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Extract only required files for ES2002a and metadata
print("Extracting required files from manual zip...")
with zipfile.ZipFile(MANUAL_ZIP, "r") as z_man:
    for n in z_man.namelist():
        if "ES2002a" in n or n in ("corpusResources/meetings.xml", "corpusResources/participants.xml", "ontologies/da-types.xml"):
            target = EXTRACT_DIR / "manual" / n
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as f:
                f.write(z_man.read(n))

print("Extracting required files from auto zip...")
with zipfile.ZipFile(AUTO_ZIP, "r") as z_auto:
    for n in z_auto.namelist():
        if "ES2002a" in n:
            target = EXTRACT_DIR / "auto" / n
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as f:
                f.write(z_auto.read(n))

print("Extraction complete. Analyzing annotations...")

# 2. Parse da-types ontology
da_types_file = EXTRACT_DIR / "manual" / "ontologies" / "da-types.xml"
da_id_to_gloss = {}
if da_types_file.exists():
    tree = ET.parse(da_types_file)
    for elem in tree.iter():
        nid = elem.attrib.get("{http://nite.sourceforge.net/}id")
        name = elem.attrib.get("name")
        gloss = elem.attrib.get("gloss")
        if nid and (name or gloss):
            da_id_to_gloss[nid] = f"{name} ({gloss})" if gloss else name

# 3. Build Inventory entries
inventory = {
    "dataset": "AMI Meeting Corpus",
    "target_session": "ES2002a",
    "manual_package": str(MANUAL_ZIP),
    "auto_package": str(AUTO_ZIP),
    "extracted_directory": str(EXTRACT_DIR),
    "annotations": []
}

# Define categories to analyze
categories_config = [
    {
        "type": "words",
        "subpath_pattern": "manual/words/ES2002a.{p}.words.xml",
        "source": "manual",
        "is_manual": True,
        "timestamp_fields": ["starttime", "endtime"],
        "label_category_fields": ["punc", "type"],
        "useful_for_audio": True,
        "useful_for_video": True,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Exact word timestamps provide precise ground-truth speech boundaries, VAD, and speaking duration.",
        "video_rationale": "Lip synchrony and mouth movement correspond to word-level timing.",
        "behavioral_rationale": "Word frequency, speaking duration, speaking turns directly correlate with active meeting participation.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Speech presence indicates vocal participation, but silence can also occur during engaged listening. It is NOT ground-truth engagement."
    },
    {
        "type": "segments",
        "subpath_pattern": "manual/segments/ES2002a.{p}.segments.xml",
        "source": "manual",
        "is_manual": True,
        "timestamp_fields": ["transcriber_start", "transcriber_end"],
        "label_category_fields": ["channel"],
        "useful_for_audio": True,
        "useful_for_video": True,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Transcriber speech turns and floor duration.",
        "video_rationale": "Speaker active state corresponds to head orientation and active conversational stance.",
        "behavioral_rationale": "Turn-taking dynamics, speaking share, floor transitions.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Speaking turns measure verbal participation, not psychological engagement."
    },
    {
        "type": "dialogue_acts",
        "subpath_pattern": "manual/dialogueActs/ES2002a.{p}.dialog-act.xml",
        "source": "manual",
        "is_manual": True,
        "timestamp_fields": ["derived_via_words_span"],
        "label_category_fields": ["da-aspect", "href", "role"],
        "useful_for_audio": True,
        "useful_for_video": True,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Acoustic prosody and intonation differ across dialogue acts (questions, backchannels, statements).",
        "video_rationale": "Head nods accompany backchannels; eye gaze shifts accompany questions and assessments.",
        "behavioral_rationale": "Classifies communicative function: Inform, Suggest, Assess, Backchannel, Elicit-Inform.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Dialogue acts describe conversational pragmatics, not engagement levels. Backchannels may suggest listening, but lack of DA does not mean disengagement."
    },
    {
        "type": "movement",
        "subpath_pattern": "manual/movement/ES2002a.{p}.movement.xml",
        "source": "manual",
        "is_manual": True,
        "timestamp_fields": ["starttime", "endtime"],
        "label_category_fields": ["type"],
        "useful_for_audio": False,
        "useful_for_video": True,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Gross body posture has minimal direct acoustic representation.",
        "video_rationale": "Directly correlates with visual posture, MediaPipe pose, and head coordinates.",
        "behavioral_rationale": "Tracks participant physical activity: sit, take_notes, move, stand_whiteboard, off_camera.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Taking notes or sitting still are posture states; note-taking can occur during high engagement, but sitting quietly is ambiguous."
    },
    {
        "type": "hand_gestures",
        "subpath_pattern": "manual/handGesture/ES2002a.{p}.hand.xml",
        "source": "manual",
        "is_manual": True,
        "timestamp_fields": ["starttime", "endtime"],
        "label_category_fields": ["type"],
        "useful_for_audio": False,
        "useful_for_video": True,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Hand gestures produce negligible audio signals.",
        "video_rationale": "Visible communicative gestures, pointing to slides/laptop/whiteboard, hand movement.",
        "behavioral_rationale": "Expressive multimodal communication and deixis.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Communicative hand gestures signal active presentation, but listeners typically keep hands idle while remaining fully engaged."
    },
    {
        "type": "topics",
        "subpath_pattern": "manual/topics/ES2002a.topic.xml",
        "source": "manual",
        "is_manual": True,
        "timestamp_fields": ["derived_via_words_span"],
        "label_category_fields": ["other_description", "scenario_topic_type"],
        "useful_for_audio": True,
        "useful_for_video": False,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Meeting phase context (opening, discussion, decision, closing) reflects conversational tempo.",
        "video_rationale": "Topic boundaries do not directly specify visual features.",
        "behavioral_rationale": "High-level meeting agenda structure.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Meeting agenda topics have no correlation with an individual's personal engagement level."
    },
    {
        "type": "decisions",
        "subpath_pattern": "manual/decision/manual/ES2002a.decision.xml",
        "source": "manual",
        "is_manual": True,
        "timestamp_fields": ["derived_via_words_span"],
        "label_category_fields": ["external"],
        "useful_for_audio": True,
        "useful_for_video": False,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Verbal consensus and agreement points.",
        "video_rationale": "Indirect visual cues during decision moments.",
        "behavioral_rationale": "Group collaborative consensus events.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Consensus moments reflect group task output, not individual engagement labels."
    },
    {
        "type": "asr_words_and_segments",
        "subpath_pattern": "auto/ASR/ASR_AS_CTM_v1.0_feb07/ES2002a.{p}.words.xml",
        "source": "automatic",
        "is_manual": False,
        "timestamp_fields": ["starttime", "endtime"],
        "label_category_fields": ["sil", "w"],
        "useful_for_audio": True,
        "useful_for_video": False,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Automated ASR baseline alignment and silence tracking.",
        "video_rationale": "No direct visual tracking.",
        "behavioral_rationale": "Automated speech activity detection benchmark.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Automatic speech recognition output; contains ASR errors and does not measure engagement."
    },
    {
        "type": "phonemes",
        "subpath_pattern": "auto/phonemes/ES2002a.{p}.asrphon.xml",
        "source": "automatic",
        "is_manual": False,
        "timestamp_fields": ["starttime", "endtime"],
        "label_category_fields": ["phoneme"],
        "useful_for_audio": True,
        "useful_for_video": False,
        "useful_for_auxiliary_behavioral": True,
        "audio_rationale": "Acoustic-phonetic alignment from forced aligner.",
        "video_rationale": "Viseme mapping if needed in future speech-animation.",
        "behavioral_rationale": "Fine-grained acoustic modeling.",
        "can_legitimately_represent_engagement": False,
        "engagement_rationale": "Low-level phonetic units; zero engagement meaning."
    }
]

for cfg in categories_config:
    pattern = cfg["subpath_pattern"]
    total_items = 0
    unique_types = set()
    speakers_covered = set()
    files_analyzed = []

    if "{p}" in pattern:
        for p in ["A", "B", "C", "D"]:
            fpath = EXTRACT_DIR / pattern.replace("{p}", p)
            if fpath.exists():
                files_analyzed.append(str(fpath.relative_to(BASE)))
                speakers_covered.add(p)
                try:
                    tree = ET.parse(fpath)
                    root = tree.getroot()
                    total_items += len(root)
                    for child in root:
                        t = child.attrib.get("type")
                        if t: unique_types.add(t)
                        # Check pointers for dialogue acts
                        for ptr in child.findall(".//{http://nite.sourceforge.net/}pointer"):
                            href = ptr.attrib.get("href", "")
                            if "da-types.xml#id(" in href:
                                da_id = href.split("da-types.xml#id(")[-1].rstrip(")")
                                unique_types.add(da_id_to_gloss.get(da_id, da_id))
                except Exception as e:
                    pass
    else:
        fpath = EXTRACT_DIR / pattern
        if fpath.exists():
            files_analyzed.append(str(fpath.relative_to(BASE)))
            speakers_covered.add("All")
            try:
                tree = ET.parse(fpath)
                root = tree.getroot()
                total_items += len(root)
                for child in root:
                    desc = child.attrib.get("other_description") or child.attrib.get("type")
                    if desc: unique_types.add(desc)
            except Exception as e:
                pass

    entry = {
        "annotation_type": cfg["type"],
        "is_manual": cfg["is_manual"],
        "source_package": cfg["source"],
        "files_analyzed": files_analyzed,
        "participants_covered": sorted(list(speakers_covered)),
        "total_instances": total_items,
        "unique_categories_sample": sorted(list(unique_types))[:15],
        "timestamp_fields": cfg["timestamp_fields"],
        "label_category_fields": cfg["label_category_fields"],
        "utility": {
            "useful_for_audio": cfg["useful_for_audio"],
            "audio_rationale": cfg["audio_rationale"],
            "useful_for_video": cfg["useful_for_video"],
            "video_rationale": cfg["video_rationale"],
            "useful_for_auxiliary_behavioral_learning": cfg["useful_for_auxiliary_behavioral"],
            "behavioral_rationale": cfg["behavioral_rationale"]
        },
        "engagement_suitability": {
            "can_legitimately_represent_engagement": cfg["can_legitimately_represent_engagement"],
            "rationale": cfg["engagement_rationale"]
        }
    }
    inventory["annotations"].append(entry)

inventory_path = REPORTS_DIR / "ami_annotation_inventory.json"
with open(inventory_path, "w") as f:
    json.dump(inventory, f, indent=2)

print(f"Annotation inventory successfully written to: {inventory_path}")
print(f"Catalogued {len(inventory['annotations'])} annotation layers.")
