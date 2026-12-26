from __future__ import annotations

from sitetune_stm.data.database import Database
from sitetune_stm.domain.annotation import Annotation, AnnotationRegion, BoundingBox, MoleculeClass, contains_box, boxes_intersect
from .base import ScopedRepository


class ClassRepository:
    def __init__(self, database: Database) -> None:
        self.database = database
        self.database.initialize()

    def add(self, molecule_class: MoleculeClass) -> MoleculeClass:
        with self.database.connect() as connection:
            connection.execute(
                "INSERT INTO molecule_classes (id, name) VALUES (?, ?)",
                (molecule_class.id, molecule_class.name),
            )
        return molecule_class

    def list(self) -> list[MoleculeClass]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT id, name FROM molecule_classes ORDER BY name"
            ).fetchall()
        return [MoleculeClass(id=str(row["id"]), name=str(row["name"])) for row in rows]

    def annotation_count(self, class_id: str) -> int:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM annotations WHERE class_id = ?",
                (class_id,),
            ).fetchone()
        return int(row["count"])

    def delete(self, class_id: str) -> None:
        with self.database.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM molecule_classes WHERE id = ?", (class_id,)
            )
            if cursor.rowcount != 1:
                raise KeyError(class_id)


class AnnotationRepository(ScopedRepository):

    def add(self, annotation: Annotation) -> Annotation:
        self.add_many([annotation])
        return annotation

    def add_many(self, annotations: list[Annotation]) -> None:
        with self.database.connect() as connection:
            for annotation in annotations:
                if self.session_id is not None:
                    scan = connection.execute(
                        "SELECT 1 FROM scans WHERE id = ? AND session_id = ?",
                        (annotation.scan_id, self.session_id),
                    ).fetchone()
                    if scan is None:
                        raise KeyError(annotation.scan_id)
                self._invalidate_regions(connection, annotation.scan_id, annotation.bbox)
                connection.execute(
                    """
                    INSERT INTO annotations
                        (id, scan_id, class_id, x, y, width, height, source, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        annotation.id,
                        annotation.scan_id,
                        annotation.class_id,
                        annotation.bbox.x,
                        annotation.bbox.y,
                        annotation.bbox.width,
                        annotation.bbox.height,
                        annotation.source,
                        annotation.created_at.isoformat(),
                    ),
                )

    def update_bbox(self, annotation_id: str, bbox: BoundingBox) -> None:
        scope = ""
        parameters: tuple = (bbox.x, bbox.y, bbox.width, bbox.height, annotation_id)
        if self.session_id is not None:
            scope = " AND scan_id IN (SELECT id FROM scans WHERE session_id = ?)"
            parameters += (self.session_id,)
        with self.database.connect() as connection:
            self._invalidate_annotation_regions(connection, annotation_id, bbox)
            cursor = connection.execute(
                f"""
                UPDATE annotations SET x = ?, y = ?, width = ?, height = ?
                WHERE id = ? {scope}
                """,
                parameters,
            )
            if cursor.rowcount != 1:
                raise KeyError(annotation_id)

    def change_class(self, annotation_id: str, class_id: str) -> None:
        scope = ""
        parameters: tuple = (class_id, annotation_id)
        if self.session_id is not None:
            scope = " AND scan_id IN (SELECT id FROM scans WHERE session_id = ?)"
            parameters += (self.session_id,)
        with self.database.connect() as connection:
            self._invalidate_annotation_regions(connection, annotation_id)
            cursor = connection.execute(
                f"UPDATE annotations SET class_id = ? WHERE id = ? {scope}",
                parameters,
            )
            if cursor.rowcount != 1:
                raise KeyError(annotation_id)
            connection.execute(
                "DELETE FROM bias_points WHERE annotation_id = ? AND class_id != ?",
                (annotation_id, class_id),
            )

    def delete(self, annotation_id: str) -> None:
        self.delete_many([annotation_id])

    def delete_many(self, annotation_ids: list[str]) -> None:
        scope = ""
        if self.session_id is not None:
            scope = " AND scan_id IN (SELECT id FROM scans WHERE session_id = ?)"
        with self.database.connect() as connection:
            for annotation_id in dict.fromkeys(annotation_ids):
                parameters = (annotation_id,)
                if self.session_id is not None:
                    parameters += (self.session_id,)
                self._invalidate_annotation_regions(connection, annotation_id)
                cursor = connection.execute(
                    f"DELETE FROM annotations WHERE id = ? {scope}", parameters
                )
                if cursor.rowcount != 1:
                    raise KeyError(annotation_id)

    def change_classes(self, annotation_ids: list[str], class_id: str) -> None:
        scope = ""
        if self.session_id is not None:
            scope = " AND scan_id IN (SELECT id FROM scans WHERE session_id = ?)"
        with self.database.connect() as connection:
            for annotation_id in dict.fromkeys(annotation_ids):
                parameters = (class_id, annotation_id)
                if self.session_id is not None:
                    parameters += (self.session_id,)
                self._invalidate_annotation_regions(connection, annotation_id)
                cursor = connection.execute(
                    f"UPDATE annotations SET class_id = ? WHERE id = ? {scope}", parameters
                )
                if cursor.rowcount != 1:
                    raise KeyError(annotation_id)
                connection.execute(
                    "DELETE FROM bias_points WHERE annotation_id = ? AND class_id != ?",
                    (annotation_id, class_id),
                )

    def list_for_scan(self, scan_id: str) -> list[Annotation]:
        scope = ""
        parameters: tuple = (scan_id,)
        if self.session_id is not None:
            scope = " AND scan_id IN (SELECT id FROM scans WHERE session_id = ?)"
            parameters += (self.session_id,)
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT id, scan_id, class_id, x, y, width, height, source, created_at
                FROM annotations WHERE scan_id = ? {scope} ORDER BY created_at, id
                """,
                parameters,
            ).fetchall()
        from datetime import datetime

        return [
            Annotation(
                id=str(row["id"]),
                scan_id=str(row["scan_id"]),
                class_id=str(row["class_id"]),
                bbox=BoundingBox(
                    x=float(row["x"]),
                    y=float(row["y"]),
                    width=float(row["width"]),
                    height=float(row["height"]),
                ),
                source=str(row["source"]),
                created_at=datetime.fromisoformat(str(row["created_at"])),
            )
            for row in rows
        ]

    def add_region(self, region: AnnotationRegion) -> AnnotationRegion:
        with self.database.connect() as connection:
            query = "SELECT 1 FROM scans WHERE id = ?"
            parameters = (region.scan_id,)
            if self.session_id is not None:
                query += " AND session_id = ?"
                parameters += (self.session_id,)
            if connection.execute(query, parameters).fetchone() is None:
                raise KeyError(region.scan_id)
            existing = connection.execute("SELECT x,y,width,height FROM annotation_regions WHERE scan_id=?", (region.scan_id,)).fetchall()
            if any(boxes_intersect(region.bbox, BoundingBox(*row)) for row in existing):
                raise ValueError("Regions must not overlap")
            b = region.bbox
            connection.execute("INSERT INTO annotation_regions VALUES (?,?,?,?,?,?,?)",
                               (region.id, region.scan_id, b.x, b.y, b.width, b.height, int(region.completed)))
        return region

    def list_regions(self, scan_id: str | None = None) -> list[AnnotationRegion]:
        query = "SELECT r.* FROM annotation_regions r JOIN scans s ON s.id=r.scan_id WHERE 1=1"
        parameters = []
        if self.session_id is not None:
            query += " AND s.session_id=?"
            parameters.append(self.session_id)
        if scan_id is not None:
            query += " AND r.scan_id=?"
            parameters.append(scan_id)
        with self.database.connect() as connection:
            rows = connection.execute(query + " ORDER BY r.rowid", parameters).fetchall()
        return [AnnotationRegion(row['scan_id'], BoundingBox(row['x'],row['y'],row['width'],row['height']), bool(row['completed']), row['id']) for row in rows]

    def set_region_completed(self, region_id: str, completed: bool) -> None:
        region = next((r for r in self.list_regions() if r.id == region_id), None)
        if region is None:
            raise KeyError(region_id)
        if completed:
            for annotation in self.list_for_scan(region.scan_id):
                if boxes_intersect(region.bbox, annotation.bbox) and not contains_box(region.bbox, annotation.bbox):
                    raise ValueError("A box crosses the region boundary. Adjust the box or redraw the region.")
        with self.database.connect() as connection:
            connection.execute("UPDATE annotation_regions SET completed=? WHERE id=?", (int(completed), region_id))

    def delete_region(self, region_id: str) -> None:
        if all(r.id != region_id for r in self.list_regions()):
            raise KeyError(region_id)
        with self.database.connect() as connection:
            connection.execute("DELETE FROM annotation_regions WHERE id=?", (region_id,))

    def training_regions_snapshot(self) -> list[dict]:
        annotations_by_scan = {}
        for annotation in self.training_snapshot():
            annotations_by_scan.setdefault(annotation["scan_id"], []).append(annotation)
        result = []
        for region in self.list_regions():
            if not region.completed:
                continue
            box = region.bbox
            included = [
                a for a in annotations_by_scan.get(region.scan_id, ())
                if contains_box(box, BoundingBox(a["x"], a["y"], a["width"], a["height"]))
            ]
            result.append({
                "id": region.id, "scan_id": region.scan_id, "x": box.x, "y": box.y,
                "width": box.width, "height": box.height, "annotations": included,
            })
        return result

    @staticmethod
    def _invalidate_regions(connection, scan_id: str, bbox: BoundingBox) -> None:
        connection.execute(
            "UPDATE annotation_regions SET completed=0 WHERE scan_id=? "
            "AND x < ? AND x+width > ? AND y < ? AND y+height > ?",
            (scan_id, bbox.x+bbox.width, bbox.x, bbox.y+bbox.height, bbox.y),
        )

    def _invalidate_annotation_regions(self, connection, annotation_id: str, new_bbox=None) -> None:
        query = "SELECT a.* FROM annotations a JOIN scans s ON s.id=a.scan_id WHERE a.id=?"
        parameters = (annotation_id,)
        if self.session_id is not None:
            query += " AND s.session_id=?"
            parameters += (self.session_id,)
        row = connection.execute(query, parameters).fetchone()
        if row is not None:
            self._invalidate_regions(connection, row['scan_id'], BoundingBox(row['x'],row['y'],row['width'],row['height']))
            if new_bbox is not None:
                self._invalidate_regions(connection, row['scan_id'], new_bbox)

    def training_snapshot(self) -> list[dict]:
        session_join = "JOIN scans AS s ON s.id = a.scan_id" if self.session_id else ""
        session_where = "WHERE s.session_id = ?" if self.session_id else ""
        parameters = (self.session_id,) if self.session_id else ()
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT a.id, a.scan_id, a.class_id, c.name AS class_name,
                       a.x, a.y, a.width, a.height
                FROM annotations AS a
                JOIN molecule_classes AS c ON c.id = a.class_id
                {session_join}
                {session_where}
                ORDER BY a.scan_id, a.id
                """,
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def summary(self) -> dict[str, int]:
        session_join = "JOIN scans AS s ON s.id = a.scan_id" if self.session_id else ""
        session_where = "WHERE s.session_id = ?" if self.session_id else ""
        parameters = (self.session_id,) if self.session_id else ()
        with self.database.connect() as connection:
            row = connection.execute(
                f"""
                SELECT COUNT(*) AS targets,
                       COUNT(DISTINCT scan_id) AS scans,
                       COUNT(DISTINCT class_id) AS classes
                FROM annotations
                AS a {session_join} {session_where}
                """,
                parameters,
            ).fetchone()
        return {
            "scans": int(row["scans"]),
            "targets": int(row["targets"]),
            "classes": int(row["classes"]),
        }
