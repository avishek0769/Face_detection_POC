import faceapi from "@vladmandic/face-api"
import canvas from "canvas"

const { Canvas, Image, ImageData } = canvas;

faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

await faceapi.nets.ssdMobilenetv1.loadFromDisk("./models")
await faceapi.nets.faceLandmark68Net.loadFromDisk("./models")
await faceapi.nets.faceRecognitionNet.loadFromDisk("./models")

async function indexingPhase() {
    const img = await canvas.loadImage("./photos/group_photo.jpg")
    const detection = await faceapi.detectAllFaces(img, new faceapi.SsdMobilenetv1Options({
        maxResults: 20,
        minConfidence: 0.5
    }))
    .withFaceLandmarks()
    .withFaceDescriptors()

    return detection.map(d => ({
        descriptor: d.descriptor,
        box: d.detection.box
    }))
}

async function matchingPhase() {
    const img = await canvas.loadImage("./photos/avishek.jpg")
    const selfie = await faceapi
        .detectSingleFace(img)
        .withFaceLandmarks()
        .withFaceDescriptor()
    
    if(!selfie) return []

    const allDetections = await indexingPhase()

    return allDetections.map(({ descriptor, box }) => {
        const distance = faceapi.euclideanDistance(
            selfie.descriptor,
            new Float32Array(descriptor)
        )
        if(distance < 0.6) return {distance, box}
    })
}

console.log(await matchingPhase())