import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import json

manual_zip = Path(r"C:\Users\ASUS\Downloads\ami_public_manual_1.6.2.zip")
auto_zip   = Path(r"C:\Users\ASUS\Downloads\ami_public_auto_1.5.1.zip")

print("--- MANUAL ZIP ES2002a FILES ---")
with zipfile.ZipFile(manual_zip, "r") as z:
    for n in sorted(z.namelist()):
        if "ES2002a" in n:
            raw = z.read(n)
            tag_name = "N/A"
            children_tags = set()
            sample_attribs = {}
            sample_text = ""
            try:
                root = ET.fromstring(raw)
                tag_name = root.tag.split("}")[-1]
                children_tags = set(c.tag.split("}")[-1] for c in root)
                first_child = next(iter(root), None)
                if first_child is not None:
                    sample_attribs = first_child.attrib
                    sample_text = (first_child.text or "").strip()[:50]
            except Exception as e:
                tag_name = f"Error: {e}"
            print(f"{n} ({len(raw)} bytes) | root={tag_name} | children={children_tags}")
            if sample_attribs:
                print(f"    sample child attribs: {sample_attribs}")

print("\n--- AUTO ZIP ES2002a FILES ---")
with zipfile.ZipFile(auto_zip, "r") as z:
    for n in sorted(z.namelist()):
        if "ES2002a" in n:
            raw = z.read(n)
            tag_name = "N/A"
            children_tags = set()
            sample_attribs = {}
            try:
                root = ET.fromstring(raw)
                tag_name = root.tag.split("}")[-1]
                children_tags = set(c.tag.split("}")[-1] for c in root)
                first_child = next(iter(root), None)
                if first_child is not None:
                    sample_attribs = first_child.attrib
            except Exception as e:
                tag_name = f"Error: {e}"
            print(f"{n} ({len(raw)} bytes) | root={tag_name} | children={children_tags}")
            if sample_attribs:
                print(f"    sample child attribs: {sample_attribs}")
