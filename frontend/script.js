const input=document.getElementById('fileInput'),drop=document.getElementById('dropArea'),choose=document.getElementById('chooseBtn'),analyze=document.getElementById('analyzeBtn'),preview=document.getElementById('previewWrap'),fileRow=document.getElementById('fileRow');
let selectedFile=null,objectUrl=null;
function formatSize(bytes){return bytes<1024*1024?(bytes/1024).toFixed(1)+' KB':(bytes/1024/1024).toFixed(2)+' MB'}
function loadFile(file){
  if(!file)return;
  const valid=file.type.startsWith('image/')||file.type.startsWith('video/');
  if(!valid){alert('Please select a valid image or video file.');return}
  selectedFile=file; if(objectUrl)URL.revokeObjectURL(objectUrl); objectUrl=URL.createObjectURL(file);
  preview.innerHTML='';preview.style.display='block';
  if(file.type.startsWith('image/')){const img=document.createElement('img');img.src=objectUrl;img.alt='Selected image preview';preview.appendChild(img)}
  else{const video=document.createElement('video');video.src=objectUrl;video.controls=true;video.muted=true;preview.appendChild(video)}
  document.getElementById('uploadTitle').textContent='Media ready to scan';
  document.getElementById('uploadText').textContent='Preview your selected file below.';
  document.querySelector('.upload-icon').style.display='none';
  document.querySelector('.file-note').style.display='none';
  fileRow.style.display='flex';document.getElementById('fileName').textContent=file.name+' · '+formatSize(file.size);
  analyze.disabled=false;document.getElementById('result').style.display='none';document.getElementById('emptyState').style.display='flex';
}
function clearFile(){
  selectedFile=null;if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=null;
  preview.innerHTML='';preview.style.display='none';fileRow.style.display='none';analyze.disabled=true;
  document.getElementById('uploadTitle').textContent='Drop your file here';document.getElementById('uploadText').textContent='Choose an image or video to begin authenticity analysis.';
  document.querySelector('.upload-icon').style.display='grid';document.querySelector('.file-note').style.display='block';input.value='';
}
choose.addEventListener('click',()=>input.click());input.addEventListener('change',e=>loadFile(e.target.files[0]));
document.getElementById('removeBtn').addEventListener('click',clearFile);
['dragenter','dragover'].forEach(evt=>drop.addEventListener(evt,e=>{e.preventDefault();drop.classList.add('drag')}));
['dragleave','drop'].forEach(evt=>drop.addEventListener(evt,e=>{e.preventDefault();drop.classList.remove('drag')}));
drop.addEventListener('drop',e=>loadFile(e.dataTransfer.files[0]));
analyze.addEventListener('click',()=>{
  if(!selectedFile)return;
  analyze.disabled=true;analyze.textContent='Analyzing media…';
  document.getElementById('emptyState').style.display='flex';document.getElementById('emptyState').querySelector('h3').textContent='Processing your media';document.getElementById('emptyState').querySelector('p').textContent='Running a simulated scan for this frontend preview…';
  document.getElementById('result').style.display='none';
  setTimeout(()=>{
    // Illustrative demo only. Replace this block with the response from your trained model API.
    // const isVideo=selectedFile.type.startsWith('video/'),isAI=Math.random()>.5,score=(85+Math.random()*13).toFixed(1);
    const color=isAI?'var(--red)':'var(--green)';
    document.getElementById('resultSymbol').textContent=isAI?'✧':'✓';document.getElementById('resultSymbol').style.background=isAI?'#3a2029':'#15372d';document.getElementById('resultSymbol').style.color=color;
    document.getElementById('resultLabel').textContent=isAI?'Likely AI-generated':'Likely authentic';document.getElementById('resultLabel').style.color=color;
    document.getElementById('resultSub').textContent='Illustrative result · Demo mode';
    document.getElementById('confidenceValue').textContent=score+'%';document.getElementById('barFill').style.width=score+'%';document.getElementById('barFill').style.background=color;
    document.getElementById('mediaType').textContent=isVideo?'VIDEO':'IMAGE';document.getElementById('mediaSize').textContent=formatSize(selectedFile.size);
    document.getElementById('emptyState').style.display='none';document.getElementById('result').style.display='block';
    analyze.disabled=false;analyze.textContent='Run scan again  →';
  },1300);
});

// analyze.addEventListener('click', () => {

//     // Demo prediction using Math.random()

// });


analyze.addEventListener('click', async () => {

    if (!selectedFile) {
        alert("Please select an image or video first!");
        return;
    }

    analyze.disabled = true;
    analyze.textContent = "Analyzing media...";

    document.getElementById('emptyState').style.display = 'flex';

    document.getElementById('emptyState')
        .querySelector('h3').textContent = 'Processing media';

    document.getElementById('emptyState')
        .querySelector('p').textContent = 'Python AI model is analyzing your file...';

    document.getElementById('result').style.display = 'none';

    try {

        // 1. Create FormData
        const formData = new FormData();

        // 2. Add selected file
        formData.append("file", selectedFile);

        // 3. Send file to Python backend
        const response = await fetch(
            "http://127.0.0.1:5000/predict",
            {
                method: "POST",
                body: formData
            }
        );

        // 4. Convert response into JSON
        const data = await response.json();

        // 5. Check for errors
        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        console.log("Backend response:", data);

        // 6. Display prediction
        showResult(data);

    } catch (error) {

        console.error("Error:", error);

        alert("Backend error: " + error.message);

        document.getElementById('emptyState').style.display = 'flex';

        document.getElementById('emptyState')
            .querySelector('h3').textContent = 'Analysis failed';

        document.getElementById('emptyState')
            .querySelector('p').textContent = 'Please check your Python backend and try again.';

    } finally {

        analyze.disabled = false;
        analyze.textContent = "Run scan again →";

    }

});

function showResult(data) {

    const prediction = data.prediction.toUpperCase();
    const confidence = Number(data.confidence);

    if (
        !["REAL", "FAKE"].includes(prediction) ||
        !Number.isFinite(confidence) ||
        confidence < 0 ||
        confidence > 100
    ) {
        throw new Error("Invalid prediction response");
    }

    const isFake = prediction === "FAKE";

    const color = isFake
        ? "var(--red)"
        : "var(--green)";

    // Prediction icon
    document.getElementById('resultSymbol').textContent =
        isFake ? "✧" : "✓";

    document.getElementById('resultSymbol').style.color = color;

    // Prediction result
    document.getElementById('resultLabel').textContent =
        isFake ? "Likely AI-generated / Fake" : "Likely Authentic / Real";

    document.getElementById('resultLabel').style.color = color;

    // Confidence percentage
    document.getElementById('confidenceValue').textContent =
        confidence.toFixed(2) + "%";

    document.getElementById('barFill').style.width =
        confidence + "%";

    document.getElementById('barFill').style.background = color;

    // Media information
    document.getElementById('mediaType').textContent =
        selectedFile.type.startsWith('video/')
        ? "VIDEO"
        : "IMAGE";

    document.getElementById('mediaSize').textContent =
        formatSize(selectedFile.size);

    document.getElementById('resultSub').textContent =
        "Analysis completed using Python model";

    // Show result
    document.getElementById('emptyState').style.display = 'none';

    document.getElementById('result').style.display = 'block';
}
JavaScript
Script
JS
async function predictImage() {
 
    const input = document.getElementById("imageInput");
 
    if (input.files.length === 0) {
 
        alert("Please select an image");
 
        return;
    }
 
    const file = input.files[0];
 
    const formData = new FormData();
 
    formData.append("image", file);
 
 
    try {
 
        const response = await fetch(
            "http://127.0.0.1:5000/predict",
            {
                method: "POST",
                body: formData
            }
        );
 
        const data = await response.json();
 
        if (data.error) {
            document.getElementById("result").innerText = data.error;
            return;
        }
 
        document.getElementById("result").innerText =
            `Prediction: ${data.prediction.toUpperCase()}
             Confidence: ${data.confidence}%`;
 
    }
 
    catch (error) {
 
        console.error(error);
 
        document.getElementById("result").innerText =
            "Error connecting to backend";
    }
}
 
async function predictVideo() {
 
    const input =
        document.getElementById("videoInput");
 
    const result =
        document.getElementById("result");
 
    if (!input.files.length) {
 
        result.innerText =
            "Please select a video.";
 
        return;
    }
 
    const video =
        input.files[0];
 
    const formData =
        new FormData();
 
    formData.append(
        "video",
        video
    );
 
    result.innerText =
        "Analyzing video...";
 
    try {
 
        const response =
            await fetch(
                "http://127.0.0.1:5000/predict-video",
                {
                    method: "POST",
                    body: formData
                }
            );
 
        const data =
            await response.json();
 
        if (data.error) {
 
            result.innerText =
                data.error;
 
            return;
        }
 
        result.innerHTML = `
            <h2>Result: ${data.prediction}</h2>
 
            <p>
                Confidence:
                ${data.confidence}%
            </p>
 
            <p>
                Fake Frames:
                ${data.fake_frames}
            </p>
 
            <p>
                Real Frames:
                ${data.real_frames}
            </p>
        `;
 
    } catch (error) {
 
        console.error(error);
 
        result.innerText =
            "Something went wrong.";
    }
}





