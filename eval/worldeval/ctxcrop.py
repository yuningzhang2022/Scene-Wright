"""Crop the S5 `context_ground` mesh to the scene's site bounds (--crop x0,y0,x1,y1)."""
import bpy, bmesh
from mathutils import Matrix

def crop(args):
    if "--crop" not in args: return 0
    x0, y0, x1, y1 = map(float, args[args.index("--crop") + 1].split(",")); n = 0
    for o in bpy.context.scene.objects:
        if o.parent is not None or o.name != "context_ground" or o.type != "MESH": continue
        me = o.data.copy(); me.transform(o.matrix_world); o.data = me; o.matrix_world = Matrix.Identity(4)
        bm = bmesh.new(); bm.from_mesh(me)
        for co, no in (((x0, 0, 0), (-1, 0, 0)), ((x1, 0, 0), (1, 0, 0)), ((0, y0, 0), (0, -1, 0)), ((0, y1, 0), (0, 1, 0))):
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no, clear_outer=True)
        bm.to_mesh(me); bm.free(); n += 1
        print("CTXCROP", o.name, len(me.polygons), "faces kept", flush=True)
    return n
