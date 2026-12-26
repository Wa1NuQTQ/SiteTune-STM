"""Match occupied sites in a translated corral without resetting contact budgets."""
from dataclasses import dataclass
import math

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.science.corral import CorralMolecule


SAME_POSE_FRACTION = .12  # endpoint error relative to the measured molecular length


def shift_molecule(molecule, shift):
    """Carry an observed pose to the next image; never use it as a device command."""
    def point(p):
        return p[0] + shift[0], p[1] + shift[1]

    return CorralMolecule(point(molecule.center), tuple(map(point, molecule.ends)),
                          tuple(map(point, molecule.corners)), molecule.score)


@dataclass(frozen=True)
class RegionSite:
    molecule: CorralMolecule
    pickup: PixelPoint | None = None
    vacant: bool = False


def _unique_nearest(options, molecule):
    ordered = sorted(options)
    margin = max(1., .05 * math.dist(*molecule.ends))
    if not ordered or (len(ordered) > 1 and ordered[1][0] - ordered[0][0] < margin):
        return None
    return ordered[0][1]


def visible_region_sites(sites, projected, occupants):
    """A single detected rod must not erase two remembered occupied sites."""
    distances = {(i, j): math.dist(obj.center, old.center)
                 for i, (site, old) in enumerate(zip(sites, projected, strict=True)) if not site.vacant
                 for j, obj in enumerate(occupants)
                 if math.dist(obj.center, old.center) <= _target_distance_limit(obj, old)}

    by_site = {i: _unique_nearest(((d, j) for (k, j), d in distances.items() if k == i), old)
               for i, old in enumerate(projected)}
    by_object = {j: _unique_nearest(((d, i) for (i, k), d in distances.items() if k == j), obj)
                 for j, obj in enumerate(occupants)}
    return {i for i, j in by_site.items() if j is not None and by_object[j] == i}


def same_pose(before, after, before_outline, after_outline):
    """Match both ends after correcting the measured translation; the model axis is unsigned."""
    dx, dy = (b-a for a, b in zip(before_outline[0], after_outline[0], strict=True))
    expected = [(x+dx, y+dy) for x, y in before.ends]
    limit = SAME_POSE_FRACTION * math.dist(*before.ends)
    return any(all(math.dist(a, b) <= limit for a, b in zip(expected, ends, strict=True))
               for ends in (after.ends, after.ends[::-1]))


@dataclass
class TargetAttempts:
    molecule: CorralMolecule  # Coordinates relative to the original planned field.
    number: int = 0
    count: int = 0
    skip_recorded: bool = False


def _target_distance_limit(first, second):
    # A rotation can move the centre by about half a molecular length. Do not
    # use the unsigned axis to create a fresh attempt budget for a rotated rod.
    return max(2., .55 * max(math.dist(*first.ends), math.dist(*second.ends)))


def associate_targets(occupants, mapped, original_outline, tracks):
    """Associate unique, drift-corrected centres without resetting ambiguous IDs."""
    dx, dy = (a-b for a, b in zip(mapped[0], original_outline[0], strict=True))
    references = [shift_molecule(obj, (-dx, -dy)) for obj in occupants]
    distances = {(j, i): math.dist(obj.center, track.molecule.center)
                 for j, obj in enumerate(references) for i, track in enumerate(tracks)
                 if math.dist(obj.center, track.molecule.center) <= _target_distance_limit(obj, track.molecule)}
    pending_objects, pending_tracks = set(range(len(references))), set(range(len(tracks)))
    matches_by_object = {}

    while pending_objects and pending_tracks:
        object_choice = {j: _unique_nearest(((distances[j, i], i) for i in pending_tracks if (j, i) in distances),
                                           references[j]) for j in pending_objects}
        track_choice = {i: _unique_nearest(((distances[j, i], j) for j in pending_objects if (j, i) in distances),
                                          tracks[i].molecule) for i in pending_tracks}
        pairs = [(j, i) for j, i in object_choice.items() if i is not None and track_choice[i] == j]
        if not pairs:
            break
        for j, i in pairs:
            matches_by_object[j] = tracks[i]
            pending_objects.remove(j)
            pending_tracks.remove(i)
    assigned, uncertain = {}, []
    for j, (original, obj) in enumerate(zip(occupants, references, strict=True)):
        if j in matches_by_object:
            track = matches_by_object[j]
            track.molecule = obj
            assigned[original] = track
        elif any(index == j for index, _ in distances):
            assigned[original] = None
            uncertain.append(original.center)
        else:
            # An unassociated rod beside a previously contacted target could be
            # that rod after a larger move. Never silently restart its budget.
            near_contacted = any(track.count and math.dist(obj.center, track.molecule.center)
                                 <= max(math.dist(*obj.ends), math.dist(*track.molecule.ends)) for track in tracks)
            if near_contacted:
                assigned[original] = None
                uncertain.append(original.center)
            else:
                track = TargetAttempts(obj)
                tracks.append(track)
                assigned[original] = track
    return assigned, uncertain
