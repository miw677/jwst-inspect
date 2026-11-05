import omni.usd


class AnalyzerManager:

    def __init__(self, config):

        self.config = config

        self.objects = []
        self.cameras = []
        self.lights = []
        self.materials = []


    def analyze(self):

        print("\n========================================")
        print("Analyzer Manager")
        print("========================================")


        stage = omni.usd.get_context().get_stage()


        if stage is None:
            raise RuntimeError(
                "No USD stage available"
            )


        print("Scanning USD stage...\n")


        for prim in stage.Traverse():

            prim_path = str(
                prim.GetPath()
            )

            prim_type = prim.GetTypeName()


            #
            # Ignore Isaac Sim internal objects
            #
            if prim_path.startswith("/OmniverseKit"):

                continue


            #
            # Geometry discovery
            #
            if prim_type in [
                "Mesh",
                "Cube",
                "Sphere",
                "Cylinder"
            ]:

                self.objects.append(
                    {
                        "path": prim_path,
                        "type": prim_type
                    }
                )

                print(
                    f"✓ Object: {prim_path} TYPE={prim_type}"
                )


            #
            # Camera discovery
            #
            elif prim_type == "Camera":

                self.cameras.append(
                    prim_path
                )

                print(
                    f"✓ Camera: {prim_path}"
                )


            #
            # Light discovery
            #
            elif "Light" in prim_type:

                self.lights.append(
                    prim_path
                )

                print(
                    f"✓ Light: {prim_path}"
                )


            #
            # Material discovery
            #
            elif prim_type == "Material":

                self.materials.append(
                    prim_path
                )

                print(
                    f"✓ Material: {prim_path}"
                )


        print("\n========================================")
        print("Scene Analysis Summary")
        print("========================================")


        print(
            f"Objects   : {len(self.objects)}"
        )

        print(
            f"Cameras   : {len(self.cameras)}"
        )

        print(
            f"Lights    : {len(self.lights)}"
        )

        print(
            f"Materials : {len(self.materials)}"
        )


        report = {

            "objects": self.objects,

            "cameras": self.cameras,

            "lights": self.lights,

            "materials": self.materials

        }


        return report
