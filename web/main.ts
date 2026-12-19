const mask = document.querySelector<HTMLImageElement>("#mask")!;
const scale = document.querySelector<HTMLInputElement>("#scale")!;
const split = document.querySelector<HTMLInputElement>("#split")!;
const coverage = document.querySelector<HTMLOutputElement>("#coverage")!;
const area = document.querySelector<HTMLOutputElement>("#area")!;

function compare() {
  document.documentElement.style.setProperty("--split",split.value+"%");
  split.setAttribute("aria-valuetext",split.value+"% photograph");
}
split.addEventListener("input",compare);
compare();

mask.decode().then(()=>{
  const canvas = document.createElement("canvas");
  canvas.width = mask.naturalWidth;
  canvas.height = mask.naturalHeight;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(mask,0,0);
  const {data} = ctx.getImageData(0,0,canvas.width,canvas.height);
  let pixels = 0;
  for(let i=0;i<data.length;i+=4) if(data[i]>=128 && data[i+3]>0) pixels++;
  coverage.value = (100*pixels/(canvas.width*canvas.height)).toFixed(2)+"%";
  document.querySelector("#count")!.textContent = pixels.toLocaleString("en-IN")+" white pixels";
  function measure(){
    const result = pixels*(scale.valueAsNumber/100)**2;
    area.value = Number.isFinite(result) && scale.valueAsNumber>0
      ? result.toLocaleString("en-IN",{maximumFractionDigits:2})+" m²" : "Scale required";
  }
  scale.addEventListener("input",measure);
  measure();
}).catch(()=>{coverage.value="Mask unavailable";scale.disabled=true});
