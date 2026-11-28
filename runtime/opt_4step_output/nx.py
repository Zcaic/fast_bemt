
import NXOpen
import NXOpen.Features
import json

data_file = "D:/Doc/fast_bemt/runtime/opt_4step_output/data.json"

with open(data_file, "r") as fin:
    data = json.load(fin)

session = NXOpen.Session.GetSession()
part = session.Parts.Work
markid = session.SetUndoMark(NXOpen.Session.MarkVisibility.Visible, "modify blade")

fe_map={}
for fe in part.Features:
    fe_map[fe.Name]=fe

for key,val in data.items():
    spline = fe_map[key]
    splineEx = part.Features.CreateStudioSplineBuilderEx(spline)
    for idx,i in enumerate(val):
        geoCon = splineEx.ConstraintManager.FindItem(idx)
        pt = geoCon.Point
        pt.SetCoordinates(NXOpen.Point3d(i[0], i[1], i[2]))

    splineEx.Evaluate()
    spline= splineEx.Commit()
    splineEx.Destroy()
    
session.UpdateManager.DoUpdate(markid)

