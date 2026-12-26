// Draws the window of the disk image and arranges it.
//
//   swift scripts/dmg.swift background assets/installer.tiff [GEIST.woff2 GEIST-MONO.woff2]
//   swift scripts/dmg.swift arrange /Volumes/NAME APP.app
//
// The look is the one of adefebrian.com, whose typeface is Geist. Without the two files the system's own is taken, so
// the finished picture is kept in assets/, and dmg.sh does not draw it again.
//
// The arrangement is written straight into the volume's .DS_Store. Asking the Finder for it with AppleScript would
// open windows and need a permission.
import AppKit

// The size at which the Finder opens a new window. The one of macOS 27 takes it even if the volume asks for another,
// so everything is placed for it. The picture is larger, so that no edge is seen when somebody enlarges the window.
let window = NSSize(width: 920, height: 408)
let titleBar: CGFloat = 28
let size = NSSize(width: 1800, height: 1100)
let icons = (app: NSPoint(x: 220, y: 184), folder: NSPoint(x: 700, y: 184))

func fail(_ text: String) -> Never {
    FileHandle.standardError.write(Data("dmg.swift: \(text)\n".utf8))
    exit(1)
}

// MARK: background

func color(_ red: Int, _ green: Int, _ blue: Int, _ alpha: CGFloat = 1) -> NSColor {
    NSColor(srgbRed: CGFloat(red) / 255, green: CGFloat(green) / 255, blue: CGFloat(blue) / 255, alpha: alpha)
}

let ink = color(11, 11, 12)
let card = color(22, 22, 24)
let hairline = color(38, 38, 42)
let paper = color(242, 242, 242)
let quiet = color(154, 156, 161)
let lime = color(212, 255, 58)
let cyan = color(61, 224, 232)
// The Finder writes the names under the icons in black or in white, by the look of the system. Both can be read on
// this one, at 4.5 to 1.
let plate = color(31, 130, 138)

func typeface(_ file: String?, size: CGFloat, weight: CGFloat, mono: Bool = false) -> NSFont {
    let own = weight >= 600 ? NSFont.Weight.semibold : .regular
    let system = mono ? NSFont.monospacedSystemFont(ofSize: size, weight: own) : .systemFont(ofSize: size, weight: own)
    guard let file, let data = NSData(contentsOfFile: file),
          let found = CTFontManagerCreateFontDescriptorsFromData(data) as? [CTFontDescriptor], let first = found.first
    else { return system }
    // `wght`, the axis of the weight, as the number that CoreText wants.
    let axis = NSNumber(value: 0x7767_6874)
    let heavier = CTFontDescriptorCreateCopyWithVariation(first, axis, weight)
    return CTFontCreateWithFontDescriptor(heavier, size, nil) as NSFont
}

/// A box with the site's cut corners: top left and bottom right.
func cut(_ box: NSRect, by corner: CGFloat) -> NSBezierPath {
    let path = NSBezierPath()
    path.move(to: NSPoint(x: box.minX + corner, y: box.minY))
    path.line(to: NSPoint(x: box.maxX, y: box.minY))
    path.line(to: NSPoint(x: box.maxX, y: box.maxY - corner))
    path.line(to: NSPoint(x: box.maxX - corner, y: box.maxY))
    path.line(to: NSPoint(x: box.minX, y: box.maxY))
    path.line(to: NSPoint(x: box.minX, y: box.minY + corner))
    path.close()
    return path
}

func drawing(scale: Int, geist: String?, mono: String?) -> NSBitmapImageRep {
    guard let image = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: Int(size.width) * scale, pixelsHigh: Int(size.height) * scale,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
        bytesPerRow: 0, bitsPerPixel: 0), let context = NSGraphicsContext(bitmapImageRep: image)?.cgContext
    else { fail("no bitmap") }
    // From the top left, as the Finder counts.
    context.translateBy(x: 0, y: size.height * CGFloat(scale))
    context.scaleBy(x: CGFloat(scale), y: -CGFloat(scale))
    NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: true)

    func fill(_ color: NSColor, _ x: CGFloat, _ y: CGFloat, _ width: CGFloat, _ height: CGFloat) {
        color.setFill()
        NSRect(x: x, y: y, width: width, height: height).fill()
    }
    /// Writes one line, its capitals centred on `middle`, and says where it ends.
    @discardableResult
    func write(_ text: String, x: CGFloat, middle: CGFloat, font: NSFont, color: NSColor, tight: CGFloat = 0) -> CGFloat {
        let look: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color, .kern: tight]
        let line = NSAttributedString(string: text, attributes: look)
        let top = middle + font.capHeight / 2 - font.ascender
        line.draw(with: NSRect(x: x, y: top, width: 900, height: 100), options: .usesLineFragmentOrigin)
        return x + line.size().width
    }

    let left: CGFloat = 52
    let right = window.width - left

    fill(ink, 0, 0, size.width, size.height)
    for x in stride(from: CGFloat(12), to: size.width, by: 20) {
        for y in stride(from: CGFloat(12), to: size.height, by: 20) { fill(color(255, 255, 255, 0.09), x, y, 1, 1) }
    }

    // The brackets of the site's menu.
    fill(paper, 24, 24, 16, 2)
    fill(paper, 24, 24, 2, 16)
    fill(lime, window.width - 40, window.height - 26, 16, 2)
    fill(lime, window.width - 26, window.height - 40, 2, 16)

    let title = typeface(geist, size: 30, weight: 600)
    let start = write("Drag Bye30FPS onto ", x: left, middle: 62, font: title, color: paper, tight: -1)
    let word = NSAttributedString(string: "Applications", attributes: [.font: title, .kern: -1]).size().width
    lime.setFill()
    cut(NSRect(x: start, y: 41, width: word + 17, height: 42), by: 6).fill()
    write("Applications", x: start + 9, middle: 62, font: title, color: ink, tight: -1)

    let small = typeface(mono, size: 12, weight: 400, mono: true)
    let rate = NSAttributedString(string: "30 > 60 FPS", attributes: [.font: small]).size().width
    let after = write("30 > ", x: right - rate, middle: 62, font: small, color: quiet)
    write("60 FPS", x: after, middle: 62, font: small, color: cyan)

    for (point, edge) in [(icons.app, hairline), (icons.folder, lime)] {
        let box = cut(NSRect(x: point.x - 168, y: 108, width: 336, height: 184).insetBy(dx: 0.5, dy: 0.5), by: 14)
        card.setFill()
        box.fill()
        edge.setStroke()
        box.lineWidth = 1
        box.stroke()
        plate.setFill()
        cut(NSRect(x: point.x - 68, y: 240, width: 136, height: 30), by: 7).fill()
    }

    // The way from one to the other, in the site's pixels.
    let line = icons.app.y - 3
    for step in 0..<11 {
        let lit = [3, 4, 7, 8, 9, 10].contains(step)
        fill(lit ? lime : color(76, 78, 84), 404 + CGFloat(step) * 8, line, 6, 6)
    }
    for (column, reach) in [(0, 3), (1, 2), (2, 1), (3, 0)] {
        for row in -reach...reach { fill(lime, 492 + CGFloat(column) * 8, line + CGFloat(row) * 8, 6, 6) }
    }

    let text = typeface(geist, size: 13, weight: 400)
    write("macOS stops it the first time. Allow it in System Settings, Privacy & Security, Open Anyway.",
          x: left, middle: 341, font: text, color: quiet)

    let button = typeface(geist, size: 14, weight: 600)
    let name = "adefebrian.com"
    let width = NSAttributedString(string: name, attributes: [.font: button]).size().width
    lime.setFill()
    cut(NSRect(x: right - width - 32, y: 324, width: width + 32, height: 34), by: 10).fill()
    write(name, x: right - width - 16, middle: 341, font: button, color: ink)

    image.size = size
    return image
}

// MARK: .DS_Store

extension Data {
    mutating func put(_ value: UInt32) { Swift.withUnsafeBytes(of: value.bigEndian) { append(contentsOf: $0) } }
    mutating func put(_ text: String) { append(contentsOf: text.utf8) }
}

/// One thing that the Finder knows about a file: here always four letters and a piece of data.
struct Record {
    let file: String
    let code: String
    let value: Data

    var bytes: Data {
        var out = Data()
        let name = Array(file.utf16)
        out.put(UInt32(name.count))
        for unit in name { Swift.withUnsafeBytes(of: unit.bigEndian) { out.append(contentsOf: $0) } }
        out.put(code)
        out.put("blob")
        out.put(UInt32(value.count))
        out.append(value)
        return out
    }
}

/// A file in the format of the Finder: a buddy allocator with a tree that here is a single leaf.
func store(_ records: [Record]) -> Data {
    let sorted = records.sorted { ($0.file.lowercased(), $0.code) < ($1.file.lowercased(), $1.code) }
    var leaf = Data()
    leaf.put(0)
    leaf.put(UInt32(sorted.count))
    for record in sorted { leaf.append(record.bytes) }

    var leafPower = 12
    while leaf.count > 1 << leafPower { leafPower += 1 }

    // Blocks: 0 the list of blocks, 1 the head of the tree, 2 the leaf. Each lies at a multiple of its own size.
    let head = (at: 32, power: 5)
    let list = (at: 2048, power: 11)
    let node = (at: max(4096, 1 << leafPower), power: leafPower)

    var tree = Data()
    for value in [2, 0, UInt32(sorted.count), 1, 4096] as [UInt32] { tree.put(value) }

    var root = Data()
    root.put(3)
    root.put(0)
    for block in [list, head, node] { root.put(UInt32(block.at | block.power)) }
    for _ in 3..<256 { root.put(0) }
    root.put(1)
    root.append(4)
    root.put("DSDB")
    root.put(1)

    // What is free, by size. The Finder takes room from here when it writes into the file.
    var free = [[Int]](repeating: [], count: 32)
    let used = [(0, 32), (head.at, 1 << head.power), (list.at, 1 << list.power), (node.at, 1 << node.power)]
    func split(_ at: Int, _ power: Int) {
        let end = at + (power < 31 ? 1 << power : Int(1) << 31)
        if !used.contains(where: { $0.0 < end && $0.0 + $0.1 > at }) { return free[power].append(at) }
        if used.contains(where: { $0.0 == at && $0.1 == 1 << power }) { return }
        split(at, power - 1)
        split(at + (1 << (power - 1)), power - 1)
    }
    split(0, 31)
    for power in 0..<32 {
        root.put(UInt32(free[power].count))
        for at in free[power] { root.put(UInt32(at)) }
    }

    var file = Data()
    file.put(1)
    file.put("Bud1")
    file.put(UInt32(list.at))
    file.put(UInt32(1 << list.power))
    file.put(UInt32(list.at))
    file.append(contentsOf: [0, 0, 0x10, 0x0c, 0, 0, 0, 0x87, 0, 0, 0x20, 0x0b, 0, 0, 0, 0])
    func place(_ data: Data, _ block: (at: Int, power: Int)) {
        precondition(data.count <= 1 << block.power, "a block is too small")
        let start = 4 + block.at
        if file.count < start + (1 << block.power) {
            file.append(Data(count: start + (1 << block.power) - file.count))
        }
        file.replaceSubrange(start..<start + data.count, with: data)
    }
    place(tree, head)
    place(root, list)
    place(leaf, node)
    return file
}

/// An alias, the older kind of reference to a file. The Finder keeps the background of a window as one. The call is
/// no longer offered to Swift, but it is still there.
func alias(to path: String) -> Data {
    typealias MakeRef = @convention(c) (UnsafePointer<CChar>, UnsafeMutableRawPointer, UnsafeMutableRawPointer?) -> Int32
    typealias NewAlias = @convention(c) (
        UnsafeRawPointer?, UnsafeRawPointer, UnsafeMutablePointer<UnsafeMutablePointer<UnsafeMutableRawPointer?>?>
    ) -> Int16
    typealias AliasSize = @convention(c) (UnsafeMutablePointer<UnsafeMutableRawPointer?>) -> Int
    let library = dlopen("/System/Library/Frameworks/CoreServices.framework/CoreServices", RTLD_NOW)
    guard let ref = dlsym(library, "FSPathMakeRef"), let new = dlsym(library, "FSNewAlias"),
          let length = dlsym(library, "GetAliasSize")
    else { fail("this macOS makes no aliases") }
    var file = [UInt8](repeating: 0, count: 80)
    var folder = file
    let parent = (path as NSString).deletingLastPathComponent
    guard unsafeBitCast(ref, to: MakeRef.self)(path, &file, nil) == 0,
          unsafeBitCast(ref, to: MakeRef.self)(parent, &folder, nil) == 0
    else { fail("cannot refer to \(path)") }
    var handle: UnsafeMutablePointer<UnsafeMutableRawPointer?>?
    guard unsafeBitCast(new, to: NewAlias.self)(folder, file, &handle) == 0, let handle, let start = handle.pointee
    else { fail("no alias of \(path)") }
    return Data(bytes: start, count: unsafeBitCast(length, to: AliasSize.self)(handle))
}

func arrange(volume: String, app: String) throws {
    let picture = volume + "/.background/background.tiff"
    func list(_ value: [String: Any]) throws -> Data {
        try PropertyListSerialization.data(fromPropertyList: value, format: .binary, options: 0)
    }
    func place(_ point: NSPoint) -> Data {
        var out = Data()
        out.put(UInt32(point.x))
        out.put(UInt32(point.y))
        out.put(0xffff_ffff)
        out.put(0xffff_0000)
        return out
    }
    let frame = "{{200, 200}, {\(Int(window.width)), \(Int(window.height + titleBar))}}"
    let bounds: [String: Any] = [
        "ContainerShowSidebar": false, "ShowPathbar": false, "ShowSidebar": false, "ShowStatusBar": false,
        "ShowTabView": false, "ShowToolbar": false, "WindowBounds": frame,
    ]
    let view: [String: Any] = [
        "arrangeBy": "none", "backgroundColorBlue": 1.0, "backgroundColorGreen": 1.0, "backgroundColorRed": 1.0,
        "backgroundImageAlias": alias(to: picture), "backgroundType": 2, "gridOffsetX": 0.0, "gridOffsetY": 0.0,
        "gridSpacing": 100.0, "iconSize": 112.0, "labelOnBottom": true, "scrollPositionX": 0.0,
        "scrollPositionY": 0.0, "showIconPreview": true, "showItemInfo": false, "textSize": 13.0,
        "viewOptionsVersion": 1,
    ]
    let mark = try URL(fileURLWithPath: picture).bookmarkData(
        options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil)
    let records = [
        Record(file: ".", code: "bwsp", value: try list(bounds)),
        Record(file: ".", code: "icvp", value: try list(view)),
        Record(file: ".", code: "pBBk", value: mark),
        Record(file: app, code: "Iloc", value: place(icons.app)),
        Record(file: "Applications", code: "Iloc", value: place(icons.folder)),
    ]
    try store(records).write(to: URL(fileURLWithPath: volume + "/.DS_Store"))
}

let words = CommandLine.arguments.dropFirst()
switch (words.first, words.count) {
case ("background", 2), ("background", 4):
    let files = Array(words.dropFirst(2))
    let data = NSBitmapImageRep.representationOfImageReps(
        in: [1, 2].map { drawing(scale: $0, geist: files.first, mono: files.last) }, using: .tiff,
        properties: [.compressionMethod: 5])
    guard let data else { fail("no picture") }
    try data.write(to: URL(fileURLWithPath: words[words.startIndex + 1]))
case ("arrange", 3):
    try arrange(volume: words[words.startIndex + 1], app: words.last!)
default:
    fail("usage: background FILE.tiff [GEIST GEIST-MONO] | arrange VOLUME APP")
}
