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
            let expandedSize = CGSize(width: 300, height: 82)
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
            check(expandedOrigin.x == 550, "upward expansion should center at x=550, got \(expandedOrigin.x)")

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
            let expandedSize = CGSize(width: 300, height: 82)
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

        // 10. Line-by-line vertical rolling viewport geometry (stationary lines 1-2, smooth 1-line slide on line 3+).
        do {
            let normalized = HUDRollingDraftLayout.normalize("  正在测试  实时翻译\n效果 ")
            check(normalized == "正在测试 实时翻译 效果", "normalize unexpected: \(normalized)")

            let w: CGFloat = 370
            let vh = HUDRollingDraftLayout.viewportHeight // 38 (2 lines x 19pt)
            let lh = HUDRollingDraftLayout.lineHeight     // 19

            // Line 1: pinned at top (y = 19), no scroll animation.
            let g1 = HUDRollingDraftLayout.geometry(contentHeight: lh, previousContentHeight: 0, viewportWidth: w, viewportHeight: vh)
            check(g1.labelFrame == CGRect(x: 0, y: lh, width: w, height: lh) && g1.animationStartY == nil, "line 1 geometry unexpected: \(g1)")

            // Line 2: fills viewport (y = 0); line 1 stays at y=19..38 with zero movement, no scroll animation.
            let g2 = HUDRollingDraftLayout.geometry(contentHeight: lh * 2, previousContentHeight: lh, viewportWidth: w, viewportHeight: vh)
            check(g2.labelFrame == CGRect(x: 0, y: 0, width: w, height: lh * 2) && g2.animationStartY == nil, "line 2 geometry unexpected: \(g2)")

            // Line 3: triggers smooth 1-line upward slide (starts at y = -19 -> animates to y = 0).
            let g3 = HUDRollingDraftLayout.geometry(contentHeight: lh * 3, previousContentHeight: lh * 2, viewportWidth: w, viewportHeight: vh)
            check(g3.labelFrame == CGRect(x: 0, y: 0, width: w, height: lh * 3) && g3.animationStartY == -lh, "line 3 slide unexpected: \(g3)")

            // Still typing on Line 3: stationary (no redundant animation).
            let g3Stay = HUDRollingDraftLayout.geometry(contentHeight: lh * 3, previousContentHeight: lh * 3, viewportWidth: w, viewportHeight: vh)
            check(g3Stay.labelFrame == CGRect(x: 0, y: 0, width: w, height: lh * 3) && g3Stay.animationStartY == nil, "staying on line 3 should not re-animate: \(g3Stay)")

            // Line 4: triggers another smooth 1-line upward slide (-19 -> 0).
            let g4 = HUDRollingDraftLayout.geometry(contentHeight: lh * 4, previousContentHeight: lh * 3, viewportWidth: w, viewportHeight: vh)
            check(g4.labelFrame == CGRect(x: 0, y: 0, width: w, height: lh * 4) && g4.animationStartY == -lh, "line 4 slide unexpected: \(g4)")
        }

        // 11. Session visual stability: 20 consecutive utterances in fixed draft mode have 0 size changes.
        do {
            var model = HUDSessionStabilityModel()
            model.beginSession(preferDraftBox: true)
            check(model.layoutMode == .draftFixed && model.draftState == .empty, "draft session must start expanded with empty draft")
            check(model.isExpanded(forSessionPresentation: true), "starting/listening/finishing must stay expanded in draftFixed mode")

            var sizeTransitions = 0
            var wasExpanded = model.isExpanded(forSessionPresentation: true)
            for i in 1...20 {
                model.receiveLiveDraft("第\(i)句正在说话")
                let expLive = model.isExpanded(forSessionPresentation: true)
                if expLive != wasExpanded { sizeTransitions += 1; wasExpanded = expLive }
                check(model.draftState == .live("第\(i)句正在说话"), "live draft mismatch at \(i)")

                let shouldScheduleFade = model.settleDraft("第\(i)句定稿。")
                let expSettled = model.isExpanded(forSessionPresentation: true)
                if expSettled != wasExpanded { sizeTransitions += 1; wasExpanded = expSettled }
                check(shouldScheduleFade && model.draftState == .settled("第\(i)句定稿。"), "settled draft mismatch at \(i)")

                // Simulate 5-second auto-fade clearing settled text without collapsing outer frame.
                model.clearDraft()
                let expEmpty = model.isExpanded(forSessionPresentation: true)
                if expEmpty != wasExpanded { sizeTransitions += 1; wasExpanded = expEmpty }
                check(model.draftState == .empty, "auto-clear must leave draft empty")
            }
            check(sizeTransitions == 0, "20 utterances in draftFixed mode must have 0 size transitions, got \(sizeTransitions)")
            check(HUDSessionStabilityModel.settledAutoClearDelay == 5.0, "expected 5s settled fade delay")
            check(HUDSessionStabilityModel.settledTextAlpha == 0.35, "expected 35% settled text opacity")

            model.endSession()
            check(model.layoutMode == nil && model.draftState == .empty, "endSession must reset layoutMode and draftState")
        }

        // 12. Native AX compact session stays compact on final, and one-way latches if downgraded mid-session.
        do {
            var model = HUDSessionStabilityModel()
            model.beginSession(preferDraftBox: false)
            check(model.layoutMode == .compactFixed && !model.isExpanded(forSessionPresentation: true), "AX session must start compact")
            let settledInCompact = model.settleDraft("直接写入原生输入框的句子。")
            check(!settledInCompact && model.draftState == .empty && !model.isExpanded(forSessionPresentation: true), "compact AX session must not expand on final")

            // Unexpected fallback to HUD draft upgrades once and latches for the remainder of the session.
            model.receiveLiveDraft("降级到悬浮窗草稿")
            check(model.layoutMode == .draftFixed && model.isExpanded(forSessionPresentation: true), "fallback must upgrade to draftFixed")
            model.clearDraft()
            check(model.layoutMode == .draftFixed && model.isExpanded(forSessionPresentation: true), "draftFixed must not shrink back after clearing draft")
            model.endSession()
            check(model.layoutMode == nil, "endSession clears latched mode")
        }

        print("PASS: multi-display HUD mouse-anchor, Dynamic Island line-by-line roll, session visual stability, and cross-display drag self-test (12 cases)")
    }
}
