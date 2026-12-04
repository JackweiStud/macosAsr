import Foundation

@main
enum HUDMultiScreenSelfTest {
    private static func check(_ condition: @autoclosure () -> Bool, _ message: String) {
        if !condition() {
            fputs("FAIL: \(message)\n", stderr)
            exit(1)
        }
    }

    static func main() {
        let primary = HUDScreenBounds(
            frame: CGRect(x: 0, y: 0, width: 1512, height: 982),
            visibleFrame: CGRect(x: 0, y: 40, width: 1512, height: 917)
        )
        let rightSecondary = HUDScreenBounds(
            frame: CGRect(x: 1512, y: 0, width: 2560, height: 1440),
            visibleFrame: CGRect(x: 1512, y: 0, width: 2560, height: 1415)
        )
        let leftSecondary = HUDScreenBounds(
            frame: CGRect(x: -1920, y: 0, width: 1920, height: 1080),
            visibleFrame: CGRect(x: -1920, y: 0, width: 1920, height: 1055)
        )
        let topSecondary = HUDScreenBounds(
            frame: CGRect(x: 0, y: 982, width: 2560, height: 1440),
            visibleFrame: CGRect(x: 0, y: 982, width: 2560, height: 1415)
        )
        let pillSize = CGSize(width: 148, height: 32)

        // 1. Primary screen: spawns centered horizontally on mouse and 26pt above it.
        do {
            let mouse = CGPoint(x: 700, y: 500)
            let origin = HUDMultiScreenLayout.anchoredPillOrigin(
                near: mouse,
                pillSize: pillSize,
                screens: [primary, rightSecondary]
            )
            check(origin.x == 626, "primary anchored X expected 626, got \(origin.x)")
            check(origin.y == 526, "primary anchored Y expected 526 (mouse.y + 26), got \(origin.y)")
        }

        // 2. Right secondary screen: spawns above mouse ON the secondary screen, never pulled back to primary.
        do {
            let mouse = CGPoint(x: 2600, y: 720)
            let origin = HUDMultiScreenLayout.anchoredPillOrigin(
                near: mouse,
                pillSize: pillSize,
                screens: [primary, rightSecondary]
            )
            check(origin.x == 2526, "right secondary anchored X expected 2526, got \(origin.x)")
            check(origin.y == 746, "right secondary anchored Y expected 746, got \(origin.y)")
            check(rightSecondary.visibleFrame.contains(CGRect(origin: origin, size: pillSize)), "pill must lie fully inside right secondary")
        }

        // 3. Left secondary screen (negative X coordinates) and top secondary screen.
        do {
            let leftMouse = CGPoint(x: -800, y: 400)
            let leftOrigin = HUDMultiScreenLayout.anchoredPillOrigin(
                near: leftMouse,
                pillSize: pillSize,
                screens: [primary, leftSecondary]
            )
            check(leftOrigin.x == -874 && leftOrigin.y == 426, "left secondary expected (-874, 426), got \(leftOrigin)")

            let topMouse = CGPoint(x: 1200, y: 1500)
            let topOrigin = HUDMultiScreenLayout.anchoredPillOrigin(
                near: topMouse,
                pillSize: pillSize,
                screens: [primary, topSecondary]
            )
            check(topOrigin.x == 1126 && topOrigin.y == 1526, "top secondary expected (1126, 1526), got \(topOrigin)")
        }

        // 4. Near top edge (e.g., clicking menu bar): automatically flips below mouse instead of clipping off top.
        do {
            let mouse = CGPoint(x: 2600, y: 1410)
            let origin = HUDMultiScreenLayout.anchoredPillOrigin(
                near: mouse,
                pillSize: pillSize,
                screens: [primary, rightSecondary]
            )
            check(origin.y == 1352, "near top edge should flip below mouse to 1352 (1410 - 26 - 32), got \(origin.y)")
            check(origin.y + pillSize.height <= rightSecondary.visibleFrame.maxY - 12, "flipped pill must stay below menu bar")
        }

        // 5. Horizontal edge clamping on secondary screen right edge (including exact boundary pixel).
        do {
            let mouse = CGPoint(x: 4072, y: 600) // exact right edge maxX of rightSecondary
            let origin = HUDMultiScreenLayout.anchoredPillOrigin(
                near: mouse,
                pillSize: pillSize,
                screens: [primary, rightSecondary]
            )
            let expectedMaxX = rightSecondary.visibleFrame.maxX - pillSize.width - 12
            check(origin.x == expectedMaxX, "right edge clamp expected \(expectedMaxX), got \(origin.x)")
        }

        // 6. Cross-display dragging has NO invisible glass wall at the seam and settles cleanly on secondary screen.
        do {
            let shadowInsetX: CGFloat = 18
            let shadowInsetBottom: CGFloat = 22
            let startPill = CGPoint(x: 1300, y: 500)
            let startPanel = CGPoint(x: startPill.x - shadowInsetX, y: startPill.y - shadowInsetBottom)
            let startMouse = CGPoint(x: 1374, y: 516)

            var panelOrigin = startPanel
            for step in stride(from: 10.0, through: 700.0, by: 10.0) {
                let currentMouse = CGPoint(x: startMouse.x + step, y: startMouse.y + 80)
                panelOrigin = HUDMultiScreenLayout.draggedPanelOrigin(
                    startPanelOrigin: startPanel,
                    startMouse: startMouse,
                    currentMouse: currentMouse
                )
            }
            let draggedPill = CGPoint(x: panelOrigin.x + shadowInsetX, y: panelOrigin.y + shadowInsetBottom)
            check(draggedPill.x == 2000, "dragged pill must freely cross seam to x=2000, got \(draggedPill.x)")

            let settled = HUDMultiScreenLayout.settledPillOrigin(
                pillOrigin: draggedPill,
                pillSize: pillSize,
                mouse: CGPoint(x: 2074, y: 596),
                screens: [primary, rightSecondary]
            )
            check(settled.x == 2000 && settled.y == 580, "settled pill on right secondary expected (2000, 580), got \(settled)")

            // Drag back onto primary screen.
            let backPanel = HUDMultiScreenLayout.draggedPanelOrigin(
                startPanelOrigin: panelOrigin,
                startMouse: CGPoint(x: 2074, y: 596),
                currentMouse: CGPoint(x: 600, y: 400)
            )
            let backPill = CGPoint(x: backPanel.x + shadowInsetX, y: backPanel.y + shadowInsetBottom)
            let settledBack = HUDMultiScreenLayout.settledPillOrigin(
                pillOrigin: backPill,
                pillSize: pillSize,
                mouse: CGPoint(x: 600, y: 400),
                screens: [primary, rightSecondary]
            )
            check(primary.visibleFrame.contains(CGRect(origin: settledBack, size: pillSize)), "drag back must settle inside primary")
        }

        // 7. Quartz hit-rect coordinate conversion across primary, right, left, and top displays.
        do {
            let primaryHeight = primary.frame.height
            let rightPill = CGRect(x: 2000, y: 580, width: 148, height: 32)
            let qRight = HUDMultiScreenLayout.quartzHitRect(forAppKitPillFrame: rightPill, primaryScreenHeight: primaryHeight)
            check(qRight.origin.x == 1996 && qRight.origin.y == 366, "right quartz hit rect mismatch: \(qRight)")

            let leftPill = CGRect(x: -500, y: 200, width: 148, height: 32)
            let qLeft = HUDMultiScreenLayout.quartzHitRect(forAppKitPillFrame: leftPill, primaryScreenHeight: primaryHeight)
            check(qLeft.origin.x == -504 && qLeft.origin.y == 746, "left quartz hit rect mismatch: \(qLeft)")

            let topPill = CGRect(x: 400, y: 1200, width: 148, height: 32)
            let qTop = HUDMultiScreenLayout.quartzHitRect(forAppKitPillFrame: topPill, primaryScreenHeight: primaryHeight)
            check(qTop.origin.x == 396 && qTop.origin.y == -254, "top quartz hit rect mismatch: \(qTop)")
        }

        // 8. Dynamic Island upward expansion preserves bottom edge (never covers input box below) and collapses cleanly.
        do {
            let compactSize = CGSize(width: 188, height: 32)
            let expandedSize = CGSize(width: 396, height: 78)
            let anchorX: CGFloat = 700
            let bottomY: CGFloat = 526

            let expandedOrigin = HUDMultiScreenLayout.anchoredResizedPillOrigin(
                anchorCenterX: anchorX,
                anchorEdgeY: bottomY,
                growthDirection: .upward,
                pillSize: expandedSize,
                screens: [primary, rightSecondary]
            )
            check(expandedOrigin.y == bottomY, "upward expansion must preserve bottom edge \(bottomY), got \(expandedOrigin.y)")
            check(expandedOrigin.x == 502, "upward expansion should center at x=502, got \(expandedOrigin.x)")

            // Near right edge: expanded card clamps inside screen, then collapsing returns to exact original anchorX.
            let edgeAnchorX: CGFloat = 1400
            let clampedExpanded = HUDMultiScreenLayout.anchoredResizedPillOrigin(
                anchorCenterX: edgeAnchorX,
                anchorEdgeY: bottomY,
                growthDirection: .upward,
                pillSize: expandedSize,
                screens: [primary, rightSecondary]
            )
            check(clampedExpanded.x + expandedSize.width <= primary.visibleFrame.maxX - 12, "expanded card must clamp inside right edge")
            let collapsedBack = HUDMultiScreenLayout.anchoredResizedPillOrigin(
                anchorCenterX: edgeAnchorX,
                anchorEdgeY: bottomY,
                growthDirection: .upward,
                pillSize: compactSize,
                screens: [primary, rightSecondary]
            )
            check(collapsedBack.x == 1306 && collapsedBack.y == bottomY, "collapsed pill drifted from anchor: \(collapsedBack)")
        }

        // 9. Downward expansion (when pill flipped below cursor near top edge) preserves top edge.
        do {
            let expandedSize = CGSize(width: 396, height: 78)
            let topEdgeY: CGFloat = 1384
            let expandedOrigin = HUDMultiScreenLayout.anchoredResizedPillOrigin(
                anchorCenterX: 2600,
                anchorEdgeY: topEdgeY,
                growthDirection: .downward,
                pillSize: expandedSize,
                screens: [primary, rightSecondary]
            )
            check(expandedOrigin.y + expandedSize.height == topEdgeY, "downward expansion must preserve top edge \(topEdgeY), got \(expandedOrigin.y + expandedSize.height)")
        }

        // 10. Draft preview formatter normalizes whitespace and head-truncates long text to keep latest words visible.
        do {
            let short = HUDDraftPreviewFormatter.format("  正在测试  实时翻译\n效果 ")
            check(short.text == "正在测试 实时翻译 效果" && !short.truncatedHead, "short draft unexpected: \(short)")

            let longZh = "昨天开启中文翻译成英文以后，偶尔会出现输入框里面一部分是中文一部分是英文的现象，现在我们把它放进悬浮灵动岛预览彻底根治这个问题。"
            let formatted = HUDDraftPreviewFormatter.format(longZh, maxVisualUnits: 46.0)
            check(formatted.truncatedHead, "long CJK draft should head-truncate")
            check(formatted.text.hasPrefix("…"), "head-truncated draft must start with ellipsis: \(formatted.text)")
            check(formatted.text.hasSuffix("彻底根治这个问题。"), "head-truncated draft must preserve latest spoken tail: \(formatted.text)")
            check(formatted.fadedPrefixCount > 0, "head-truncated draft should fade leading prefix")
        }

        print("PASS: multi-display HUD mouse-anchor, Dynamic Island expansion, and cross-display drag self-test (10 cases)")
    }
}
