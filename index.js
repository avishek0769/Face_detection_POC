import faceapi from "@vladmandic/face-api"
import canvas from "canvas"
import fs from "fs"

const { Canvas, Image, ImageData } = canvas;

faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

await faceapi.nets.ssdMobilenetv1.loadFromDisk("./models")
await faceapi.nets.faceLandmark68Net.loadFromDisk("./models")
await faceapi.nets.faceRecognitionNet.loadFromDisk("./models")

const loadImage = "./photos/difficult-3.jpg"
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
    const img = await canvas.loadImage("./photos/avishek.jpg")
    const selfie = await faceapi
        .detectSingleFace(img)
        .withFaceLandmarks()
        .withFaceDescriptor()

    if (!selfie) return []

    const allDetections = await indexingPhase()

    return allDetections.map(({ descriptor, box }) => {
        const distance = faceapi.euclideanDistance(
            selfie.descriptor,
            new Float32Array(descriptor)
        )
        if(distance < threshold) return { distance, box }
        // return { distance, box }
    })
}

async function visualizeMatch() {
    const matches = (await matchingPhase()).filter(Boolean)
    const img = await canvas.loadImage(loadImage)
    const c = canvas.createCanvas(img.width * scale, img.height * scale)
    const ctx = c.getContext("2d")
    ctx.drawImage(img, 0, 0, img.width * scale, img.height * scale)

    matches.forEach(({ box, distance }) => {
        ctx.strokeStyle = "red"
        ctx.lineWidth = 8
        ctx.strokeRect(box._x, box._y, box._width, box._height)

        ctx.fillStyle = "red"
        ctx.font = "120px Arial"
        ctx.fillText(`${distance.toFixed(3)}`, box._x, box._y - 10)
    })

    const buffer = c.toBuffer("image/jpeg")
    fs.writeFileSync("./output/result.jpg", buffer)
    console.log("Saved to output/result.jpg")
}

visualizeMatch()