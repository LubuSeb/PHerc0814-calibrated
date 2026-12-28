// Public scanner volumes only. Neuroglancer takes level-zero XYZ, including
// the fractional part. All three OME pyramids use voxel units and no offset.
const scannerURL = (() => {
  const sources = {
    "march": {
      "path": "PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr",
      "xyz": [
        23891,
        23891,
        74568
      ]
    },
    "august": {
      "path": "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
      "xyz": [
        5784,
        5784,
        19390
      ]
    },
    "may": {
      "path": "PHerc0814/volumes/20260521123630-1.129um-0.2m-59keV-masked.zarr",
      "xyz": [
        20284,
        22078,
        46721
      ]
    }
  };
  const root = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/";
  const shader = "#uicontrol invlerp normalized\nvoid main() { emitGrayscale(normalized()); }";
  return (month,point) => {
    const source = Object.hasOwn(sources,month) && sources[month];
    if (!source || point?.length !== 3) return null;
    const position = Array.from(point);
    if (!position.every((v,i)=>Number.isFinite(v) && v >= 0 && v <= source.xyz[i]-1)) return null;
    const state = {
      dimensions:{x:[1,""],y:[1,""],z:[1,""]}, position,
      crossSectionScale:0.5, projectionScale:128,
      layers:[{type:"image",source:"zarr://"+root+source.path,name:"CT",shader}],
      layout:"4panel"
    };
    return root+"_apps/ng/index.html#!"+encodeURIComponent(JSON.stringify(state));
  };
})();

// Clear the previous destination on gaps and pending edits, including the
// context-menu target. A plain anchor opens the viewer only on user action.
function updateScanner(month,xyz,label) {
  const a = document.getElementById("ct-"+month);
  const url = scannerURL(month,xyz);
  if (!url) {
    a.removeAttribute("href");
    a.hidden = true;
    return;
  }
  a.href = url;
  a.hidden = false;
  a.title = label+" · XYZ "+Array.from(xyz,n=>n.toFixed(3)).join(", ");
}
