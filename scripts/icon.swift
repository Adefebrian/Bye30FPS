// icon.swift FOLDER.iconset: draws the app's icon in every size macOS asks for: frames on the move, the last one whole.
import AppKit

let folder = CommandLine.arguments[1]
try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
let space = CGColorSpace(name: CGColorSpace.displayP3)!

func color(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: space, components: [r / 255, g / 255, b / 255, a])!
}

func frame(_ x: CGFloat, _ y: CGFloat, grown: CGFloat = 0) -> CGPath {
    let place = CGRect(x: x - 190, y: y - 130, width: 380, height: 260).insetBy(dx: -grown, dy: -grown)
    return CGPath(roundedRect: place, cornerWidth: 58 + grown, cornerHeight: 58 + grown, transform: nil)
}

func draw(_ c: CGContext, scale: CGFloat) {
    let body = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824), cornerWidth: 186, cornerHeight: 186, transform: nil)
    c.saveGState()
    c.setShadow(offset: CGSize(width: 0, height: -10 * scale), blur: 24 * scale, color: color(0, 0, 0, 0.3))
    c.addPath(body); c.setFillColor(color(232, 54, 93)); c.fillPath()
    c.restoreGState()
    c.saveGState()
    c.addPath(body); c.clip()
    let sky = CGGradient(colorsSpace: space, colors: [color(255, 180, 88), color(241, 86, 82), color(192, 36, 106)] as CFArray, locations: [0, 0.55, 1])!
    c.drawLinearGradient(sky, start: CGPoint(x: 260, y: 924), end: CGPoint(x: 764, y: 100), options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    c.addPath(body); c.setStrokeColor(color(255, 255, 255, 0.35)); c.setLineWidth(8); c.strokePath()
    c.restoreGState()
    c.beginTransparencyLayer(auxiliaryInfo: nil)
    for (x, y, strength) in [(440, 584, 0.4), (512, 528, 0.68), (584, 472, 1)] as [(CGFloat, CGFloat, CGFloat)] {
        c.setBlendMode(.clear); c.addPath(frame(x, y, grown: 18)); c.fillPath()
        c.setBlendMode(.normal); c.addPath(frame(x, y)); c.setFillColor(color(255, 255, 255, strength)); c.fillPath()
    }
    c.setBlendMode(.clear); c.setLineJoin(.round); c.setLineWidth(22)
    c.move(to: CGPoint(x: 552, y: 530)); c.addLine(to: CGPoint(x: 552, y: 414)); c.addLine(to: CGPoint(x: 648, y: 472)); c.closePath()
    c.drawPath(using: .fillStroke)
    c.endTransparencyLayer()
}

for (points, factor) in [(16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)] {
    let side = points * factor
    let c = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0, space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let scale = CGFloat(side) / 1024
    c.scaleBy(x: scale, y: scale)
    draw(c, scale: scale)
    let png = NSBitmapImageRep(cgImage: c.makeImage()!).representation(using: .png, properties: [:])!
    try png.write(to: URL(fileURLWithPath: "\(folder)/icon_\(points)x\(points)\(factor == 2 ? "@2x" : "").png"))
}
