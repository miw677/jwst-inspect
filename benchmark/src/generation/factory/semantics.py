from pxr import UsdSemantics


class SemanticManager:

    def __init__(self, config):

        self.config = config

        self.enabled = False
        self.mappings = {}
        self.path_rules = []

        semantics_cfg = self.config.get(
            "semantics",
            {}
        )

        self.enabled = semantics_cfg.get(
            "enabled",
            False
        )

        self.mappings = semantics_cfg.get(
            "mappings",
            {}
        )

        self.path_rules = semantics_cfg.get(
            "path_rules",
            []
        )

    def _apply_label(
        self,
        prim,
        prim_path,
        label,
        applied
    ):

        labels_api = UsdSemantics.LabelsAPI.Apply(
            prim,
            "class"
        )

        labels_attribute = labels_api.GetLabelsAttr()

        existing_labels = labels_attribute.Get()

        if existing_labels is None:
            existing_labels = []

        existing_labels = list(
            existing_labels
        )

        if label not in existing_labels:

            existing_labels.append(
                label
            )

            labels_attribute.Set(
                existing_labels
            )

        applied.append(
            {
                "prim": prim_path,
                "class": label
            }
        )

    def apply(self, stage):

        print("\n========================================")
        print("Semantic Manager")
        print("========================================")

        if not self.enabled:

            print(
                "Semantic labeling disabled."
            )

            return {
                "enabled": False,
                "applied": []
            }

        if (
            not self.mappings
            and
            not self.path_rules
        ):

            print(
                "Semantic labeling enabled, "
                "but no mappings or path rules "
                "were configured."
            )

            return {
                "enabled": True,
                "applied": []
            }

        applied = []

        # ========================================
        # 1. Explicit mappings
        # ========================================

        for prim_path, label in self.mappings.items():

            prim = stage.GetPrimAtPath(
                prim_path
            )

            if not prim.IsValid():

                print(
                    f"WARNING: Prim not found: "
                    f"{prim_path}"
                )

                continue

            self._apply_label(
                prim,
                prim_path,
                label,
                applied
            )

            print(
                f"✓ {prim_path} -> "
                f"class:{label}"
            )

        # ========================================
        # 2. Path-based Mesh classification
        # ========================================

        path_rule_counts = {}

        for rule in self.path_rules:

            label = rule.get(
                "class"
            )

            contains = rule.get(
                "contains",
                []
            )

            if not label:
                continue

            path_rule_counts[
                label
            ] = 0

        for prim in stage.Traverse():

            if prim.GetTypeName() != "Mesh":
                continue

            prim_path = str(
                prim.GetPath()
            )

            lower_path = prim_path.lower()

            for rule in self.path_rules:

                label = rule.get(
                    "class"
                )

                contains = rule.get(
                    "contains",
                    []
                )

                if not label:
                    continue

                matched = any(
                    keyword.lower() in lower_path
                    for keyword in contains
                )

                if not matched:
                    continue

                self._apply_label(
                    prim,
                    prim_path,
                    label,
                    applied
                )

                path_rule_counts[
                    label
                ] += 1

                # IMPORTANT:
                # first matching rule wins
                break

        print("\n========================================")
        print("Semantic Summary")
        print("========================================")

        print(
            f"Explicit mappings configured : "
            f"{len(self.mappings)}"
        )

        print(
            f"Path rules configured        : "
            f"{len(self.path_rules)}"
        )

        print(
            f"Total labels applied         : "
            f"{len(applied)}"
        )

        if self.path_rules:

            print(
                "\nPath rule classification:"
            )

            for label, count in (
                path_rule_counts.items()
            ):

                print(
                    f"  {label:24s} "
                    f"{count:5d}"
                )

        return {
            "enabled": True,
            "applied": applied,
            "path_rule_counts": path_rule_counts
        }

    def inspect(self, stage):

        print("\n========================================")
        print("Semantic Validation")
        print("========================================")

        results = []

        # ========================================
        # Explicit mappings
        # ========================================

        for prim_path in self.mappings:

            prim = stage.GetPrimAtPath(
                prim_path
            )

            if not prim.IsValid():

                print(
                    f"✗ Missing prim: "
                    f"{prim_path}"
                )

                results.append(
                    {
                        "prim": prim_path,
                        "valid": False
                    }
                )

                continue

            labels_api = (
                UsdSemantics.LabelsAPI
                .Get
            )(
                prim,
                "class"
            )

            if not labels_api:

                print(
                    f"✗ No class semantics: "
                    f"{prim_path}"
                )

                results.append(
                    {
                        "prim": prim_path,
                        "valid": False
                    }
                )

                continue

            labels = (
                labels_api
                .GetLabelsAttr()
                .Get()
            )

            if labels is None:
                labels = []

            print(
                f"✓ {prim_path} -> "
                f"class:{list(labels)}"
            )

            results.append(
                {
                    "prim": prim_path,
                    "valid": True,
                    "labels": list(labels)
                }
            )

        # ========================================
        # Path-rule validation summary
        # ========================================

        if self.path_rules:

            counts = {}

            for rule in self.path_rules:

                label = rule.get(
                    "class"
                )

                if label:
                    counts[label] = 0

            for prim in stage.Traverse():

                if prim.GetTypeName() != "Mesh":
                    continue

                labels_api = (
                    UsdSemantics.LabelsAPI
                    .Get
                )(
                    prim,
                    "class"
                )

                if not labels_api:
                    continue

                labels = (
                    labels_api
                    .GetLabelsAttr()
                    .Get()
                )

                if not labels:
                    continue

                for label in labels:

                    if label in counts:
                        counts[label] += 1

            print(
                "\nPath-rule validation:"
            )

            for label, count in counts.items():

                print(
                    f"  {label:24s} "
                    f"{count:5d}"
                )

        return results
