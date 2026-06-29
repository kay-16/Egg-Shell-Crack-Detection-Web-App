import os
import re


# ── Per-tap filename ──────────────────────────────────────────────────────────

def get_tap_filename(base_name_no_ext, tap_index):
    """
    Return a wav filename that embeds the tap number so each recording is unique.

    Example
    -------
    get_tap_filename("egg100-5-cracked-1-p4-sv0", 2)
    → "egg100-5-cracked-1-p4-sv0-tap2.wav"
    """
    return f"{base_name_no_ext}-tap{tap_index}.wav"


# ── Derived filenames ─────────────────────────────────────────────────────────

def get_cleaned_filename(filename):
    """Append '-cleaned' before the extension."""
    base, ext = os.path.splitext(filename)
    return f"{base}-cleaned{ext}"


def get_npy_filename(cleaned_filename):
    """Replace extension with .npy."""
    base, _ = os.path.splitext(cleaned_filename)
    return f"{base}.npy"


# ── Metadata extraction ───────────────────────────────────────────────────────

def extract_metadata(filename):
    """
    Parse egg recording metadata from a filename that follows the convention:
        egg<N>-<fold>-<cracked|uncracked>-<target>-p<point>-sv<sv>.wav

    The '-tap<N>' suffix (if present) is stripped before matching so tap-indexed
    filenames work transparently.
    """
    base = os.path.splitext(filename)[0]

    # Strip optional tap suffix (e.g. "-tap2") before parsing
    base = re.sub(r"-tap\d+$", "", base)

    match = re.match(
        r"egg(\d+)-(\d)-(cracked|uncracked)-(\d)-p(\d)-sv(\d)", base
    )

    if not match:
        raise ValueError(f"Filename format invalid: '{filename}'")

    fold          = int(match.group(2))
    target_status = match.group(3)
    target        = int(match.group(4))
    point         = int(match.group(5))
    sv            = int(match.group(6))

    return {
        "fold":          fold,
        "target_status": target_status,
        "target":        target,
        "point":         point,
        "sv":            sv,
    }