-- Baseball Helper (Roblox client script, written for the Xeno executor)
-- Features: Ball ESP (predicted strike-zone crossing), teleport to ball, fly, walk speed,
-- infinite jump, jump power. Uses only standard Roblox APIs; getgenv/gethui/require are optional.
--
-- Game-specific values are NOT known for this experience and live in CONFIG.Ball / CONFIG.Plate.
-- Until they are filled in, the ball is found by a movement heuristic (see README.md).

local CONFIG = {
	Ball = {
		-- UNKNOWN for this game: full path of the ball part, e.g. "Workspace.Folder.Ball".
		-- "" = not used. Find it with the "공 스캔" button while a pitch is in the air.
		Path = "",
		-- UNKNOWN for this game: exact Name of the ball part (any parent). "" = not used.
		Name = "",
		-- Auto-detect heuristic (uncalibrated): small, roughly round part that moves fast.
		MaxSize = 3,          -- studs, largest dimension
		MinRoundness = 0.6,   -- smallest / largest dimension
		MinSpeed = 20,        -- studs/s; slower movement is not treated as a thrown ball
		MaxSpeed = 2000,      -- studs/s; faster jumps are teleports/respawns, not flight
		ScanInterval = 0.1,   -- s between movement scans of candidate parts
		LoseAfter = 2.0,      -- s the current ball may stay still before another mover replaces it
		MaxCandidates = 20000,
	},
	Plate = {
		-- UNKNOWN for this game: full path of the home plate part. "" = use your own character
		-- as the anchor of the strike-zone plane (works when you are the batter).
		Path = "",
		Offset = 0,           -- studs along the pitch direction from the anchor to the plane (uncalibrated)
	},
	Predict = {
		Window = 0.3,         -- s of recent samples used for the fit
		MinSamples = 4,
		MinSpan = 0.05,       -- s; shorter sample spans are too noisy to fit
		MaxSamples = 60,
		StaleAfter = 0.25,    -- s without position change resets the track
		MaxLookahead = 3.0,   -- s; crossings further ahead are ignored
	},
	Esp = {
		Color = Color3.fromRGB(0, 230, 255),
		Transparency = 0.5,   -- 0 = opaque, 1 = invisible
		RadiusScale = 1.5,    -- marker radius relative to the ball's projected radius
		MinRadiusPx = 12,
		MaxRadiusPx = 90,
		Smoothing = 0.4,      -- 0 = raw prediction, closer to 1 = smoother but laggier
	},
	Teleport = {
		HeightOffset = 3,     -- studs above the ball
	},
	Movement = {
		WalkSpeed = 50,
		JumpPower = 100,      -- converted to JumpHeight when the humanoid uses JumpHeight
		FlySpeed = 60,
	},
	Keys = {
		ToggleGui = Enum.KeyCode.RightShift,
		FlyUp = Enum.KeyCode.Space,
		FlyDown = Enum.KeyCode.LeftControl,
	},
}

-- BEGIN PURE MATH (no Roblox API; checked outside the game)
local PMath = {}

-- Least-squares fit v(t) = c0 + c1*t + c2*t^2 over n samples.
-- ts are seconds relative to the newest sample (<= 0); span = -ts[1] > 0 normalizes t for conditioning.
function PMath.fitQuadratic(ts, vs, n, span)
	local s1, s2, s3, s4 = 0, 0, 0, 0
	local b0, b1, b2 = 0, 0, 0
	for i = 1, n do
		local u = ts[i] / span
		local u2 = u * u
		local v = vs[i]
		s1 = s1 + u
		s2 = s2 + u2
		s3 = s3 + u2 * u
		s4 = s4 + u2 * u2
		b0 = b0 + v
		b1 = b1 + v * u
		b2 = b2 + v * u2
	end
	local s0 = n
	local det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2)
	if math.abs(det) < 1e-9 * n * n * n then
		return nil
	end
	local d0 = b0 * (s2 * s4 - s3 * s3) - s1 * (b1 * s4 - s3 * b2) + s2 * (b1 * s3 - s2 * b2)
	local d1 = s0 * (b1 * s4 - s3 * b2) - b0 * (s1 * s4 - s3 * s2) + s2 * (s1 * b2 - b1 * s2)
	local d2 = s0 * (s2 * b2 - b1 * s3) - s1 * (s1 * b2 - b1 * s2) + b0 * (s1 * s3 - s2 * s2)
	return d0 / det, (d1 / det) / span, (d2 / det) / (span * span)
end

-- Smallest root t of A*t^2 + B*t + C = 0 with 0 < t <= maxT, or nil.
function PMath.solveCrossing(A, B, C, maxT)
	local best = nil
	local function consider(t)
		if t > 0 and t <= maxT and (best == nil or t < best) then
			best = t
		end
	end
	if math.abs(A) < 1e-9 then
		if math.abs(B) < 1e-9 then
			return nil
		end
		consider(-C / B)
	else
		local disc = B * B - 4 * A * C
		if disc < 0 then
			return nil
		end
		local sq = math.sqrt(disc)
		local q = -0.5 * (B + (B >= 0 and sq or -sq))
		consider(q / A)
		if q ~= 0 then
			consider(C / q)
		end
	end
	return best
end

-- Fits the recent trajectory and returns where it crosses the plane through (ax, ay, az) with unit
-- normal (nx, ny, nz) pointing along the travel direction: x, y, z, secondsAhead. nil if it never does
-- within maxT or has already crossed. ts are absolute times, oldest first.
function PMath.predictPlaneCrossing(ts, xs, ys, zs, n, ax, ay, az, nx, ny, nz, maxT)
	local tLast = ts[n]
	local rel = {}
	for i = 1, n do
		rel[i] = ts[i] - tLast
	end
	local span = -rel[1]
	if span <= 0 then
		return nil
	end
	local x0, x1, x2 = PMath.fitQuadratic(rel, xs, n, span)
	local y0, y1, y2 = PMath.fitQuadratic(rel, ys, n, span)
	local z0, z1, z2 = PMath.fitQuadratic(rel, zs, n, span)
	if not (x0 and y0 and z0) then
		return nil
	end
	local C = nx * (x0 - ax) + ny * (y0 - ay) + nz * (z0 - az)
	if C >= 0 then
		return nil
	end
	local A = nx * x2 + ny * y2 + nz * z2
	local B = nx * x1 + ny * y1 + nz * z1
	local t = PMath.solveCrossing(A, B, C, maxT)
	if not t then
		return nil
	end
	local t2 = t * t
	return x0 + x1 * t + x2 * t2, y0 + y1 * t + y2 * t2, z0 + z1 * t + z2 * t2, t
end

-- Projected radius in pixels of a sphere of worldRadius at camera depth; fovDeg is vertical FOV.
function PMath.screenRadius(worldRadius, depth, viewportHeight, fovDeg)
	if depth <= 0 then
		return nil
	end
	return worldRadius * (viewportHeight * 0.5) / (depth * math.tan(math.rad(fovDeg) * 0.5))
end

-- Jump apex height for an initial jump velocity (JumpPower) under gravity g.
function PMath.jumpHeightFromPower(power, gravity)
	return power * power / (2 * gravity)
end

function PMath.clamp(v, lo, hi)
	if v < lo then return lo end
	if v > hi then return hi end
	return v
end
-- END PURE MATH

local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local UserInputService = game:GetService("UserInputService")
local StarterGui = game:GetService("StarterGui")

local LocalPlayer = Players.LocalPlayer
local genv = (type(getgenv) == "function" and getgenv()) or _G

if type(genv.BaseballHelperUnload) == "function" then
	pcall(genv.BaseballHelperUnload)
end

local connections = {}
local function track(conn)
	connections[#connections + 1] = conn
	return conn
end

local function notify(text)
	print("[BaseballHelper] " .. text)
	pcall(function()
		StarterGui:SetCore("SendNotification", { Title = "Baseball Helper", Text = text, Duration = 3 })
	end)
end

local State = {
	BallEsp = false,
	Fly = false,
	WalkSpeed = false,
	InfJump = false,
	JumpPower = false,
	Unloaded = false,
}

local function getCharacterParts()
	local char = LocalPlayer.Character
	if not char then return nil end
	local hum = char:FindFirstChildOfClass("Humanoid")
	if not hum or hum.Health <= 0 then return nil end
	local root = char:FindFirstChild("HumanoidRootPart") or hum.RootPart
	if not root then return nil end
	return char, hum, root
end

local function resolvePath(path)
	if path == nil or path == "" then return nil end
	local node = game
	for segment in string.gmatch(path, "[^%.]+") do
		local nextNode
		if node == game then
			local ok, svc = pcall(game.GetService, game, segment)
			nextNode = (ok and svc) or game:FindFirstChild(segment)
		else
			nextNode = node:FindFirstChild(segment)
		end
		if not nextNode then return nil end
		node = nextNode
	end
	return node
end

local function toBallPart(inst)
	if inst == nil then return nil end
	if inst:IsA("BasePart") then return inst end
	if inst:IsA("Model") then
		return inst.PrimaryPart or inst:FindFirstChildWhichIsA("BasePart", true)
	end
	return nil
end

local function isInCharacter(inst)
	local node = inst.Parent
	while node and node ~= workspace and node ~= game do
		if node:IsA("Model") and (Players:GetPlayerFromCharacter(node) or node:FindFirstChildOfClass("Humanoid")) then
			return true
		end
		node = node.Parent
	end
	return false
end

----------------------------------------------------------------------------------------------------
-- Ball detection
----------------------------------------------------------------------------------------------------

local Detector = {
	candidates = {},   -- [BasePart] = true
	count = 0,
	lastPos = {},      -- [BasePart] = Vector3 at the previous scan
	movers = {},       -- [BasePart] = { maxSpeed, lastSeen }
	current = nil,
	currentMovedAt = 0,
	time = 0,
	lastScan = 0,
	pathCache = nil,
	pathRetryAt = 0,
	statusAt = 0,
	capWarned = false,
}

local function isCandidate(inst)
	if not inst:IsA("BasePart") or inst:IsA("Terrain") then return false end
	if CONFIG.Ball.Name ~= "" then
		return inst.Name == CONFIG.Ball.Name
	end
	local s = inst.Size
	local mx = math.max(s.X, s.Y, s.Z)
	local mn = math.min(s.X, s.Y, s.Z)
	if mx <= 0 or mx > CONFIG.Ball.MaxSize or mn / mx < CONFIG.Ball.MinRoundness then return false end
	return not isInCharacter(inst)
end

local function addCandidate(inst)
	if Detector.candidates[inst] or not isCandidate(inst) then return end
	if Detector.count >= CONFIG.Ball.MaxCandidates then
		if not Detector.capWarned then
			Detector.capWarned = true
			notify("후보 파트가 너무 많아 자동 감지가 일부만 동작해. CONFIG.Ball.Name/Path를 설정해 줘.")
		end
		return
	end
	Detector.candidates[inst] = true
	Detector.count = Detector.count + 1
end

local function removeCandidate(inst)
	if Detector.candidates[inst] then
		Detector.candidates[inst] = nil
		Detector.count = Detector.count - 1
	end
	Detector.lastPos[inst] = nil
	Detector.movers[inst] = nil
	if Detector.current == inst then
		Detector.current = nil
	end
end

local function rebuildCandidates()
	Detector.candidates, Detector.count, Detector.lastPos, Detector.movers = {}, 0, {}, {}
	Detector.current, Detector.capWarned = nil, false
	for _, inst in ipairs(workspace:GetDescendants()) do
		addCandidate(inst)
	end
end

local function scanMovers(now)
	local dt = now - Detector.lastScan
	Detector.lastScan = now
	if dt <= 0 then return end
	local best, bestSpeed = nil, 0
	for part in pairs(Detector.candidates) do
		if part.Parent == nil then
			removeCandidate(part)
		else
			local pos = part.Position
			local last = Detector.lastPos[part]
			Detector.lastPos[part] = pos
			if last then
				local speed = (pos - last).Magnitude / dt
				if speed >= CONFIG.Ball.MinSpeed and speed <= CONFIG.Ball.MaxSpeed then
					local m = Detector.movers[part]
					if m then
						if speed > m.maxSpeed then m.maxSpeed = speed end
						m.lastSeen = now
					else
						Detector.movers[part] = { maxSpeed = speed, lastSeen = now }
					end
					if part == Detector.current then
						Detector.currentMovedAt = now
					elseif speed > bestSpeed then
						best, bestSpeed = part, speed
					end
				end
			end
		end
	end
	for part, m in pairs(Detector.movers) do
		if now - m.lastSeen > 10 then Detector.movers[part] = nil end
	end

	local cur = Detector.current
	local curStale = cur == nil or cur.Parent == nil or (now - Detector.currentMovedAt > CONFIG.Ball.LoseAfter)
	if best and curStale and not isInCharacter(best) then
		Detector.current = best
		Detector.currentMovedAt = now
	elseif cur == nil and CONFIG.Ball.Name ~= "" then
		-- Name mode: a matching part is the ball even before it moves.
		for part in pairs(Detector.candidates) do
			Detector.current = part
			Detector.currentMovedAt = now
			break
		end
	end
end

local function getBall()
	if CONFIG.Ball.Path ~= "" then
		local cached = Detector.pathCache
		if cached and cached.Parent then return cached end
		if Detector.time >= Detector.pathRetryAt then
			Detector.pathRetryAt = Detector.time + 0.5
			Detector.pathCache = toBallPart(resolvePath(CONFIG.Ball.Path))
		end
		return Detector.pathCache
	end
	local cur = Detector.current
	if cur and cur.Parent then return cur end
	return nil
end

local function printScan()
	local list = {}
	for part, m in pairs(Detector.movers) do
		if part.Parent and Detector.time - m.lastSeen <= 5 then
			list[#list + 1] = { part = part, m = m }
		end
	end
	table.sort(list, function(a, b) return a.m.maxSpeed > b.m.maxSpeed end)
	print(string.format("[BaseballHelper] candidates: %d, recent movers: %d (last 5 s)", Detector.count, #list))
	for i = 1, math.min(#list, 15) do
		local e = list[i]
		local s = e.part.Size
		print(string.format("  #%d %s  class=%s  size=(%.2f, %.2f, %.2f)  maxSpeed=%.1f  %.1fs ago%s",
			i, e.part:GetFullName(), e.part.ClassName, s.X, s.Y, s.Z, e.m.maxSpeed,
			Detector.time - e.m.lastSeen, (e.part == Detector.current) and "  <- current" or ""))
	end
	local ball = getBall()
	print("[BaseballHelper] current ball: " .. (ball and ball:GetFullName() or "none"))
	local names, seen = {}, {}
	for _, e in ipairs(list) do
		local name = e.part.Name
		if not seen[name] then
			seen[name] = true
			names[#names + 1] = name
		end
	end
	notify(#names > 0 and ("움직인 파트 " .. #names .. "개를 '공 고정' 목록에 넣었어.") or "최근 5초 동안 움직인 공 후보가 없어. 투구 중에 다시 눌러 줘.")
	return names
end

----------------------------------------------------------------------------------------------------
-- Trajectory tracking and ESP
----------------------------------------------------------------------------------------------------

local Tracker = { part = nil, ts = {}, xs = {}, ys = {}, zs = {}, n = 0, startPos = nil, lastPos = nil, lastChange = 0, time = 0 }

local function trackerReset(part)
	Tracker.part = part
	Tracker.ts, Tracker.xs, Tracker.ys, Tracker.zs, Tracker.n = {}, {}, {}, {}, 0
	Tracker.startPos, Tracker.lastPos = nil, nil
end

local function trackerSample(part, now)
	if Tracker.part ~= part then
		trackerReset(part)
	end
	local pos = part.Position
	local lp = Tracker.lastPos
	if lp and pos == lp then
		if now - Tracker.lastChange > CONFIG.Predict.StaleAfter then
			trackerReset(part)
		end
		return
	end
	if lp then
		local dt = now - Tracker.lastChange
		local speed = (pos - lp).Magnitude / math.max(dt, 1e-4)
		if dt > CONFIG.Predict.StaleAfter or speed < CONFIG.Ball.MinSpeed or speed > CONFIG.Ball.MaxSpeed then
			trackerReset(part)
		end
	end
	local n = Tracker.n + 1
	Tracker.n = n
	Tracker.ts[n], Tracker.xs[n], Tracker.ys[n], Tracker.zs[n] = now, pos.X, pos.Y, pos.Z
	if n == 1 then Tracker.startPos = pos end
	Tracker.lastPos, Tracker.lastChange = pos, now

	while Tracker.n > 0 and (now - Tracker.ts[1] > CONFIG.Predict.Window or Tracker.n > CONFIG.Predict.MaxSamples) do
		table.remove(Tracker.ts, 1)
		table.remove(Tracker.xs, 1)
		table.remove(Tracker.ys, 1)
		table.remove(Tracker.zs, 1)
		Tracker.n = Tracker.n - 1
	end
end

local function getAnchorPosition()
	if CONFIG.Plate.Path ~= "" then
		local plate = toBallPart(resolvePath(CONFIG.Plate.Path))
		return plate and plate.Position
	end
	local _, _, root = getCharacterParts()
	return root and root.Position
end

-- Returns predicted world position of the plate-plane crossing for the tracked ball, or nil.
local function predictCrossing()
	if Tracker.n < CONFIG.Predict.MinSamples then return nil end
	if Tracker.ts[Tracker.n] - Tracker.ts[1] < CONFIG.Predict.MinSpan then return nil end
	local anchor = getAnchorPosition()
	if not anchor or not Tracker.startPos then return nil end
	local d = anchor - Tracker.startPos
	local flat = Vector3.new(d.X, 0, d.Z)
	if flat.Magnitude < 1 then return nil end
	local nrm = flat.Unit
	local p = anchor + nrm * CONFIG.Plate.Offset
	local x, y, z = PMath.predictPlaneCrossing(Tracker.ts, Tracker.xs, Tracker.ys, Tracker.zs, Tracker.n,
		p.X, p.Y, p.Z, nrm.X, nrm.Y, nrm.Z, CONFIG.Predict.MaxLookahead)
	if not x or x ~= x or y ~= y or z ~= z then return nil end
	return Vector3.new(x, y, z)
end

----------------------------------------------------------------------------------------------------
-- GUI
----------------------------------------------------------------------------------------------------

local gui = Instance.new("ScreenGui")
gui.Name = "BaseballHelper"
gui.ResetOnSpawn = false
gui.IgnoreGuiInset = true
gui.DisplayOrder = 1000
gui.ZIndexBehavior = Enum.ZIndexBehavior.Sibling
do
	local parent
	if type(gethui) == "function" then
		local ok, h = pcall(gethui)
		if ok and typeof(h) == "Instance" then parent = h end
	end
	if not parent then
		local ok = pcall(function() gui.Parent = game:GetService("CoreGui") end)
		if not ok then parent = LocalPlayer:WaitForChild("PlayerGui") end
	end
	if parent then gui.Parent = parent end
end

local marker = Instance.new("Frame")
marker.Name = "PredictedBall"
marker.AnchorPoint = Vector2.new(0.5, 0.5)
marker.BorderSizePixel = 0
marker.Visible = false
marker.Parent = gui
Instance.new("UICorner", marker).CornerRadius = UDim.new(1, 0)
local markerStroke = Instance.new("UIStroke")
markerStroke.Thickness = 2
markerStroke.Parent = marker

local function applyMarkerStyle()
	marker.BackgroundColor3 = CONFIG.Esp.Color
	marker.BackgroundTransparency = CONFIG.Esp.Transparency
	markerStroke.Color = CONFIG.Esp.Color
	markerStroke.Transparency = math.min(1, CONFIG.Esp.Transparency * 0.6)
end
applyMarkerStyle()

----------------------------------------------------------------------------------------------------
-- Movement features
----------------------------------------------------------------------------------------------------

local Saved = { hum = nil, walk = nil, jumpPower = nil, jumpHeight = nil }

local function captureOriginals(hum)
	if Saved.hum ~= hum then
		Saved.hum = hum
		Saved.walk = hum.WalkSpeed
		Saved.jumpPower = hum.JumpPower
		Saved.jumpHeight = hum.JumpHeight
	end
end

local function restoreWalk()
	local _, hum = getCharacterParts()
	if hum and Saved.hum == hum then hum.WalkSpeed = Saved.walk end
end

local function restoreJump()
	local _, hum = getCharacterParts()
	if hum and Saved.hum == hum then
		hum.JumpPower = Saved.jumpPower
		hum.JumpHeight = Saved.jumpHeight
	end
end

local Fly = { root = nil, hum = nil, att = nil, lv = nil, ao = nil, controls = nil }

local function destroyFlyObjects()
	for _, key in ipairs({ "ao", "lv", "att" }) do
		local obj = Fly[key]
		if obj then pcall(function() obj:Destroy() end) end
		Fly[key] = nil
	end
	if Fly.hum and Fly.hum.Parent then
		Fly.hum.PlatformStand = false
		pcall(function() Fly.hum:ChangeState(Enum.HumanoidStateType.GettingUp) end)
	end
	if Fly.root and Fly.root.Parent then
		Fly.root.AssemblyLinearVelocity = Vector3.zero
	end
	Fly.root, Fly.hum = nil, nil
end

local function createFlyObjects(root, hum)
	local att = Instance.new("Attachment")
	att.Name = "BH_FlyAttachment"
	att.Parent = root
	local lv = Instance.new("LinearVelocity")
	lv.Attachment0 = att
	lv.RelativeTo = Enum.ActuatorRelativeTo.World
	lv.VelocityConstraintMode = Enum.VelocityConstraintMode.Vector
	lv.MaxForce = math.huge
	lv.VectorVelocity = Vector3.zero
	lv.Parent = root
	local ao = Instance.new("AlignOrientation")
	ao.Mode = Enum.OrientationAlignmentMode.OneAttachment
	ao.Attachment0 = att
	ao.RigidityEnabled = true
	ao.CFrame = root.CFrame - root.CFrame.Position
	ao.Parent = root
	Fly.root, Fly.hum, Fly.att, Fly.lv, Fly.ao = root, hum, att, lv, ao
end

local function getControls()
	if Fly.controls == nil then
		local ok, controls = pcall(function()
			local playerScripts = LocalPlayer:FindFirstChild("PlayerScripts")
			local module = playerScripts and playerScripts:FindFirstChild("PlayerModule")
			return require(module):GetControls()
		end)
		Fly.controls = (ok and controls) or false
	end
	return Fly.controls or nil
end

-- Camera-relative move vector: x = right, z = backward (PlayerModule convention).
local function readMoveVector()
	local controls = getControls()
	if controls then
		local ok, mv = pcall(controls.GetMoveVector, controls)
		if ok and typeof(mv) == "Vector3" then return mv end
	end
	if UserInputService:GetFocusedTextBox() then return Vector3.zero end
	local x, z = 0, 0
	if UserInputService:IsKeyDown(Enum.KeyCode.D) then x = x + 1 end
	if UserInputService:IsKeyDown(Enum.KeyCode.A) then x = x - 1 end
	if UserInputService:IsKeyDown(Enum.KeyCode.S) then z = z + 1 end
	if UserInputService:IsKeyDown(Enum.KeyCode.W) then z = z - 1 end
	return Vector3.new(x, 0, z)
end

local function flyStep()
	local _, hum, root = getCharacterParts()
	if not hum then
		if Fly.root then destroyFlyObjects() end
		return
	end
	if Fly.root ~= root or not (Fly.lv and Fly.lv.Parent) then
		destroyFlyObjects()
		createFlyObjects(root, hum)
	end
	local cam = workspace.CurrentCamera
	local dir = cam.CFrame:VectorToWorldSpace(readMoveVector())
	if dir.Magnitude > 1 then dir = dir.Unit end
	local vertical = 0
	if not UserInputService:GetFocusedTextBox() then
		if UserInputService:IsKeyDown(CONFIG.Keys.FlyUp) then vertical = vertical + 1 end
		if UserInputService:IsKeyDown(CONFIG.Keys.FlyDown) then vertical = vertical - 1 end
	end
	local speed = CONFIG.Movement.FlySpeed
	Fly.lv.VectorVelocity = dir * speed + Vector3.new(0, vertical * speed, 0)
	local look = cam.CFrame.LookVector
	local flat = Vector3.new(look.X, 0, look.Z)
	if flat.Magnitude > 1e-3 then
		Fly.ao.CFrame = CFrame.lookAt(Vector3.zero, flat.Unit)
	end
	hum.PlatformStand = true
end

local function teleportToBall()
	local ball = getBall()
	if not ball then
		notify("공을 찾지 못했어. 공이 움직인 뒤 다시 누르거나 CONFIG.Ball을 설정해 줘.")
		return
	end
	local char, _, root = getCharacterParts()
	if not char then
		notify("캐릭터가 없어.")
		return
	end
	local rotation = root.CFrame - root.CFrame.Position
	root.AssemblyLinearVelocity = Vector3.zero
	char:PivotTo(CFrame.new(ball.Position + Vector3.new(0, CONFIG.Teleport.HeightOffset, 0)) * rotation)
end

----------------------------------------------------------------------------------------------------
-- Build menu
----------------------------------------------------------------------------------------------------

local UI_URL = "https://raw.githubusercontent.com/1xyoz/1xyoz-ui/main/main.lua"
local UI_IDS = {
	"BH_BallEsp", "BH_BallLock", "BH_EspTransparency", "BH_EspColor", "BH_Fly", "BH_FlySpeed",
	"BH_WalkSpeed", "BH_WalkSpeedValue", "BH_InfJump", "BH_JumpPower", "BH_JumpPowerValue",
}

-- Returns library, ownsLibrary  or  nil, errorText.
local function loadUiLibrary()
	local existing = genv.OneXyozUILibrary
	if type(existing) == "table" and not existing._dead and existing.Window and existing.ScreenGui then
		return existing, false
	end
	print("[BaseballHelper] loading UI: " .. UI_URL)
	local okGet, src = pcall(function() return game:HttpGet(UI_URL) end)
	if not okGet or type(src) ~= "string" then
		return nil, "HttpGet 실패: " .. tostring(src)
	end
	if type(loadstring) ~= "function" then
		return nil, "이 실행기에 loadstring이 없음"
	end
	local chunk, err = loadstring(src)
	if not chunk then
		-- 1xyoz-ui main.lua currently has a duplicated tail after its first `return Library`
		-- (syntax error at line 876); the part up to that return is the complete library.
		local at = string.find(src, "\nreturn Library\n", 1, true)
		if at then
			print("[BaseballHelper] UI source has a syntax error (" .. tostring(err) .. "), loading its first part")
			chunk, err = loadstring(string.sub(src, 1, at + 14))
		end
	end
	if not chunk then
		return nil, "UI 컴파일 실패: " .. tostring(err)
	end
	local okRun, lib = pcall(chunk)
	if not okRun or type(lib) ~= "table" or type(lib.CreateWindow) ~= "function" then
		return nil, "UI 실행 실패: " .. tostring(lib)
	end
	return lib, true
end

print("[BaseballHelper] starting")
local Ui, uiOwned = loadUiLibrary()
if not Ui then
	notify("UI 로드 실패: " .. tostring(uiOwned))
	gui:Destroy()
	error("[BaseballHelper] UI load failed: " .. tostring(uiOwned))
end

print("[BaseballHelper] UI ready (" .. (uiOwned and "loaded" or "reused") .. ")")
local uiWindow = Ui:CreateWindow()
local tab = uiWindow:AddTab("main")
tab:ShowTab()

local function unload() end -- replaced below; referenced by the Unload button

local ballBox = tab:AddLeftGroupbox("Ball")
ballBox:AddToggle("BH_BallEsp", {
	Text = "Ball ESP (예측 위치)",
	Callback = function(v)
		State.BallEsp = v
		if not v then marker.Visible = false end
	end,
})
ballBox:AddSlider("BH_EspTransparency", {
	Text = "ESP 투명도 (높을수록 투명)", Min = 0, Max = 0.9, Rounding = 2, Default = CONFIG.Esp.Transparency,
	Callback = function(v)
		CONFIG.Esp.Transparency = v
		applyMarkerStyle()
	end,
})
ballBox:AddColorPicker("BH_EspColor", {
	Text = "ESP 색", Default = CONFIG.Esp.Color,
	Callback = function(c)
		CONFIG.Esp.Color = c
		applyMarkerStyle()
	end,
})
ballBox:AddDivider()
ballBox:AddButton("공으로 텔레포트", teleportToBall)
local AUTO = "자동"
local ballLock = ballBox:AddDropdown("BH_BallLock", {
	Text = "공 고정", Values = { AUTO }, Default = AUTO,
	Callback = function(v)
		local name = (v == nil or v == AUTO) and "" or tostring(v)
		if name == CONFIG.Ball.Name then return end
		CONFIG.Ball.Name = name
		rebuildCandidates()
		trackerReset(nil)
		notify(name == "" and "공: 자동 감지" or ("공 고정: " .. name))
	end,
})
ballBox:AddButton("공 스캔 (목록 갱신)", function()
	local names = printScan()
	local values = { AUTO }
	local keep = AUTO
	for _, name in ipairs(names) do
		values[#values + 1] = name
		if name == CONFIG.Ball.Name then keep = name end
	end
	if CONFIG.Ball.Name ~= "" and keep == AUTO then
		values[#values + 1] = CONFIG.Ball.Name
		keep = CONFIG.Ball.Name
	end
	ballLock:SetValues(values)
	ballLock:SetValue(keep)
end)
local ballStatus = ballBox:AddLabel("공: 찾는 중")

local moveBox = tab:AddRightGroupbox("Movement")
moveBox:AddToggle("BH_Fly", {
	Text = "Fly (카메라 방향으로 이동)",
	Callback = function(v)
		State.Fly = v
		if not v then destroyFlyObjects() end
	end,
})
moveBox:AddSlider("BH_FlySpeed", {
	Text = "Fly 속도", Min = 10, Max = 300, Default = CONFIG.Movement.FlySpeed,
	Callback = function(v) CONFIG.Movement.FlySpeed = v end,
})
moveBox:AddDivider()
moveBox:AddToggle("BH_WalkSpeed", {
	Text = "워크 스피드",
	Callback = function(v)
		State.WalkSpeed = v
		if not v then restoreWalk() end
	end,
})
moveBox:AddSlider("BH_WalkSpeedValue", {
	Text = "워크 스피드 값", Min = 16, Max = 300, Default = CONFIG.Movement.WalkSpeed,
	Callback = function(v) CONFIG.Movement.WalkSpeed = v end,
})
moveBox:AddDivider()
moveBox:AddToggle("BH_InfJump", {
	Text = "무한 점프",
	Callback = function(v) State.InfJump = v end,
})
moveBox:AddToggle("BH_JumpPower", {
	Text = "점프력 증가",
	Callback = function(v)
		State.JumpPower = v
		if not v then restoreJump() end
	end,
})
moveBox:AddSlider("BH_JumpPowerValue", {
	Text = "점프력 값", Min = 50, Max = 500, Default = CONFIG.Movement.JumpPower,
	Callback = function(v) CONFIG.Movement.JumpPower = v end,
})

local scriptBox = tab:AddRightGroupbox("Script")
scriptBox:AddLabel("메뉴: 왼쪽 위 Toggle UI")
scriptBox:AddButton("스크립트 종료 (Unload)", function() unload() end)

local function updateBallStatus()
	local ball = getBall()
	ballStatus:SetText("공: " .. (ball and ball.Name or "없음 (투구 중 다시 확인)"))
end

----------------------------------------------------------------------------------------------------
-- Main loops
----------------------------------------------------------------------------------------------------

rebuildCandidates()
track(workspace.DescendantAdded:Connect(addCandidate))
track(workspace.DescendantRemoving:Connect(removeCandidate))

track(RunService.Heartbeat:Connect(function(dt)
	Detector.time = Detector.time + dt
	if CONFIG.Ball.Path == "" and Detector.time - Detector.lastScan >= CONFIG.Ball.ScanInterval then
		scanMovers(Detector.time)
	end
	if Detector.time >= Detector.statusAt then
		Detector.statusAt = Detector.time + 0.5
		updateBallStatus()
	end

	local _, hum = getCharacterParts()
	if hum then
		captureOriginals(hum)
		if State.WalkSpeed and hum.WalkSpeed ~= CONFIG.Movement.WalkSpeed then
			hum.WalkSpeed = CONFIG.Movement.WalkSpeed
		end
		if State.JumpPower then
			if hum.UseJumpPower then
				if hum.JumpPower ~= CONFIG.Movement.JumpPower then hum.JumpPower = CONFIG.Movement.JumpPower end
			else
				local h = PMath.jumpHeightFromPower(CONFIG.Movement.JumpPower, workspace.Gravity)
				if math.abs(hum.JumpHeight - h) > 1e-3 then hum.JumpHeight = h end
			end
		end
	end
	if State.Fly then
		flyStep()
	end
end))

local smoothPos = nil
track(RunService.RenderStepped:Connect(function(dt)
	Tracker.time = Tracker.time + dt
	if not State.BallEsp then return end
	local ball = getBall()
	if not ball then
		marker.Visible = false
		smoothPos = nil
		return
	end
	local segmentBefore = Tracker.startPos
	trackerSample(ball, Tracker.time)
	if Tracker.startPos ~= segmentBefore then smoothPos = nil end

	local world = predictCrossing()
	local cam = workspace.CurrentCamera
	if not world or not cam then
		marker.Visible = false
		smoothPos = nil
		return
	end
	local vp = cam:WorldToViewportPoint(world)
	local radius = PMath.screenRadius(math.max(ball.Size.X, ball.Size.Y, ball.Size.Z) * 0.5, vp.Z, cam.ViewportSize.Y, cam.FieldOfView)
	if not radius then
		marker.Visible = false
		return
	end
	local screen = Vector2.new(vp.X, vp.Y)
	if smoothPos then
		screen = smoothPos:Lerp(screen, 1 - CONFIG.Esp.Smoothing)
	end
	smoothPos = screen
	local r = PMath.clamp(radius * CONFIG.Esp.RadiusScale, CONFIG.Esp.MinRadiusPx, CONFIG.Esp.MaxRadiusPx)
	marker.Position = UDim2.fromOffset(screen.X, screen.Y)
	marker.Size = UDim2.fromOffset(r * 2, r * 2)
	marker.Visible = true
end))

track(UserInputService.JumpRequest:Connect(function()
	if not State.InfJump or State.Fly then return end
	local _, hum = getCharacterParts()
	if hum then hum:ChangeState(Enum.HumanoidStateType.Jumping) end
end))

track(UserInputService.InputBegan:Connect(function(input, processed)
	if processed then return end
	if input.KeyCode == CONFIG.Keys.ToggleGui then
		uiWindow:Toggle()
	end
end))

unload = function()
	if State.Unloaded then return end
	State.Unloaded = true
	State.BallEsp, State.InfJump = false, false
	if State.Fly then
		State.Fly = false
		destroyFlyObjects()
	end
	if State.WalkSpeed then State.WalkSpeed = false; restoreWalk() end
	if State.JumpPower then State.JumpPower = false; restoreJump() end
	for _, c in ipairs(connections) do
		pcall(function() c:Disconnect() end)
	end
	gui:Destroy()
	if uiOwned then
		pcall(function() Ui:Unload() end)
	else
		-- Shared library (e.g. loaded by the hub): remove only this script's groupboxes from main.
		pcall(function()
			for _, box in ipairs({ ballBox, moveBox, scriptBox }) do
				box.Instance:Destroy()
			end
			for _, id in ipairs(UI_IDS) do
				Ui.Toggles[id] = nil
				Ui.Options[id] = nil
			end
		end)
	end
	if genv.BaseballHelperUnload == unload then genv.BaseballHelperUnload = nil end
	print("[BaseballHelper] unloaded")
end
genv.BaseballHelperUnload = unload

-- If the UI library is unloaded or replaced from elsewhere, stop the features too.
track(Ui.ScreenGui.AncestryChanged:Connect(function(_, parent)
	if parent == nil then unload() end
end))

notify("로드 완료. main 탭 / 왼쪽 위 Toggle UI로 메뉴 숨기기·보이기.")
