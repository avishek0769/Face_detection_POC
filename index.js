import faceapi from "@vladmandic/face-api"
import canvas from "canvas"
import fs from "fs"

const { Canvas, Image, ImageData } = canvas;

faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

await faceapi.nets.ssdMobilenetv1.loadFromDisk("./models")
await faceapi.nets.faceLandmark68Net.loadFromDisk("./models")
await faceapi.nets.faceRecognitionNet.loadFromDisk("./models")

const loadImage = "./photos/difficult-5.jpeg"
const threshold = 0.550
const scale = 2

async function indexingPhase() {
    const img = await canvas.loadImage(loadImage)
    const c = canvas.createCanvas(img.width * scale, img.height * scale)
    const ctx = c.getContext("2d")
    ctx.drawImage(img, 0, 0, img.width * scale, img.height * scale)

    const detection = await faceapi.detectAllFaces(c, new faceapi.SsdMobilenetv1Options({
        maxResults: 30,
        minConfidence: 0.3
    }))
    .withFaceLandmarks()
    .withFaceDescriptors()

    return detection.map(d => ({
        descriptor: d.descriptor,
        box: d.detection.box
    }))
}

async function matchingPhase() {
    const img1 = await canvas.loadImage("./photos/selfie-1.jpg")
    const img2 = await canvas.loadImage("./photos/selfie-2.jpeg")

    const selfie1 = await faceapi
        .detectSingleFace(img1)
        .withFaceLandmarks()
        .withFaceDescriptor()
    const selfie2 = await faceapi
        .detectSingleFace(img2)
        .withFaceLandmarks()
        .withFaceDescriptor()

    if (!selfie1 || !selfie2) return []

    const label = new faceapi.LabeledFaceDescriptors("Avishek", [
        selfie1.descriptor,
        selfie2.descriptor,
    ])
    const allDetections = await indexingPhase()
    const matcher = new faceapi.FaceMatcher([label], threshold)

    return allDetections.map(({ descriptor, box }) => {
        const match = matcher.findBestMatch(new Float32Array(descriptor))
        if (match.label === "unknown") return null
        return { box, distance: match.distance, label: match.label }
    })
}

async function visualizeMatch() {
    const matches = (await matchingPhase()).filter(Boolean)
    const img = await canvas.loadImage(loadImage)
    const c = canvas.createCanvas(img.width * scale, img.height * scale)
    const ctx = c.getContext("2d")
    ctx.drawImage(img, 0, 0, img.width * scale, img.height * scale)

    matches.forEach(({ box, distance, label }) => {
        ctx.strokeStyle = "red"
        ctx.lineWidth = 8
        ctx.strokeRect(box._x, box._y, box._width, box._height)

        ctx.fillStyle = "red"
        ctx.font = "120px Arial"
        ctx.fillText(`${label}: ${distance.toFixed(3)}`, box._x, box._y - 10)
    })

    const buffer = c.toBuffer("image/jpeg")
    fs.writeFileSync("./output/result.jpg", buffer)
    console.log("Saved to output/result.jpg")
}

visualizeMatch()