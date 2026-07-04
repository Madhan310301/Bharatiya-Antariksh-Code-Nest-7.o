"""Merge Spring SEN1-2 data from 6 zip-extract sources into flat s1/ and s2/ folders.

For any filename appearing in more than one source, compares file sizes.
If sizes differ, STOPS and reports the conflict. If identical, skips silently.
Uses high-performance os.scandir to retrieve file sizes cache-instantly on Windows.
"""

import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

BASE = Path(r"A:\ISRO - Hackathon\SatBridge\Dataset - New")

SOURCES = [
    BASE / "spring",
    BASE / "spring-20260627T162831Z-3-001" / "spring",
    BASE / "spring-20260627T162831Z-3-003" / "spring",
    BASE / "spring-20260627T162831Z-3-004" / "spring",
    BASE / "spring-20260627T162831Z-3-005" / "spring",
    BASE / "spring-20260627T162831Z-3-006" / "spring",
]

DEST_S1 = BASE / "spring" / "s1"
DEST_S2 = BASE / "spring" / "s2"


def collect_files(modality_prefix: str) -> dict[str, list[tuple[Path, int]]]:
    """Collect all files for a modality (s1 or s2) across all sources.
    
    Returns: dict mapping filename -> list of (Path, size) tuples.
    """
    files: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    
    for src in SOURCES:
        if not src.exists():
            print(f"  [SKIP] Source not found: {src}")
            sys.stdout.flush()
            continue
        
        for subdir in sorted(src.iterdir()):
            if not subdir.is_dir():
                continue
            if not subdir.name.startswith(modality_prefix):
                continue
            # Skip the flat destination directories themselves to avoid double-processing
            if subdir.name == modality_prefix:
                continue
            
            try:
                with os.scandir(subdir) as it:
                    for entry in it:
                        if entry.is_file() and entry.name.endswith(".png"):
                            # entry.stat().st_size uses the cached attributes on Windows (no disk IO)
                            files[entry.name].append((Path(entry.path), entry.stat().st_size))
            except Exception as e:
                print(f"  [ERROR] Failed to scan {subdir}: {e}")
                sys.stdout.flush()
    
    return files


def verify_and_merge(modality_prefix: str, dest: Path) -> tuple[int, int, int, list[str]]:
    """Verify duplicates and merge files into destination.
    
    Returns: (total_unique, copied, skipped_already_in_dest, list_of_conflicts)
    """
    dest.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Collecting {modality_prefix}* files across {len(SOURCES)} sources...")
    sys.stdout.flush()
    files = collect_files(modality_prefix)
    print(f"  Found {sum(len(v) for v in files.values())} total file instances")
    print(f"  Unique filenames: {len(files)}")
    sys.stdout.flush()
    
    # Phase 1: Check for conflicts (same filename, different sizes)
    multi_source = {k: v for k, v in files.items() if len(v) > 1}
    print(f"  Filenames appearing in multiple sources: {len(multi_source)}")
    sys.stdout.flush()
    
    conflicts = []
    checked = 0
    total_multi = len(multi_source)
    for fname, paths_and_sizes in multi_source.items():
        sizes = set(size for _, size in paths_and_sizes)
        if len(sizes) > 1:
            conflict_msg = f"SIZE CONFLICT: {fname} sizes={list(sizes)} paths={[str(p) for p, _ in paths_and_sizes]}"
            conflicts.append(conflict_msg)
            print(f"  [CONFLICT] {conflict_msg}")
            sys.stdout.flush()
            continue
        checked += 1
        if checked % 10000 == 0 or checked == total_multi:
            print(f"    Verified duplicates for {checked}/{total_multi} files...")
            sys.stdout.flush()
    
    print(f"  File size-verified {checked} multi-source files, {len(conflicts)} conflict(s) found")
    sys.stdout.flush()
    
    if conflicts:
        print(f"\n  *** STOPPING: {len(conflicts)} conflict(s) detected ***")
        sys.stdout.flush()
        return len(files), 0, 0, conflicts
    
    # Phase 2: Copy files to destination
    print(f"\n  Merging into {dest}...")
    sys.stdout.flush()
    copied = 0
    skipped = 0
    for fname, paths_and_sizes in files.items():
        dest_file = dest / fname
        if dest_file.exists():
            skipped += 1
            continue
        # Copy the first available path
        shutil.copy2(paths_and_sizes[0][0], dest_file)
        copied += 1
        if copied % 10000 == 0:
            print(f"    Copied {copied} files...")
            sys.stdout.flush()
    
    print(f"  Done: {copied} copied, {skipped} already existed")
    sys.stdout.flush()
    return len(files), copied, skipped, conflicts


def main():
    print("Spring SEN1-2 Merge Script (High-Performance)")
    print(f"Base directory: {BASE}")
    print(f"Destinations: {DEST_S1}, {DEST_S2}")
    sys.stdout.flush()
    
    s1_total, s1_copied, s1_skipped, s1_conflicts = verify_and_merge("s1", DEST_S1)
    
    if s1_conflicts:
        print(f"\n*** ABORTING: {len(s1_conflicts)} SAR conflicts found ***")
        sys.stdout.flush()
        for c in s1_conflicts:
            print(f"  {c}")
        sys.exit(1)
    
    s2_total, s2_copied, s2_skipped, s2_conflicts = verify_and_merge("s2", DEST_S2)
    
    if s2_conflicts:
        print(f"\n*** ABORTING: {len(s2_conflicts)} Optical conflicts found ***")
        sys.stdout.flush()
        for c in s2_conflicts:
            print(f"  {c}")
        sys.exit(1)
    
    # Final verification
    print(f"\n{'='*60}")
    print("MERGE COMPLETE")
    print(f"  SAR (s1):     {s1_total} unique files ({s1_copied} new, {s1_skipped} existed)")
    print(f"  Optical (s2): {s2_total} unique files ({s2_copied} new, {s2_skipped} existed)")
    sys.stdout.flush()
    
    actual_s1 = len(list(DEST_S1.glob("*.png")))
    actual_s2 = len(list(DEST_S2.glob("*.png")))
    print(f"\n  Actual files in {DEST_S1}: {actual_s1}")
    print(f"  Actual files in {DEST_S2}: {actual_s2}")
    sys.stdout.flush()
    
    s1_names = {f.name for f in DEST_S1.glob("*.png")}
    s2_names = {f.name for f in DEST_S2.glob("*.png")}
    matched = sum(1 for s in s1_names if s.replace("_s1_", "_s2_") in s2_names)
    print(f"  Matched SAR<->Optical pairs: {matched}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
