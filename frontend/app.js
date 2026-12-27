$(function () {
  const player = $("#player")[0], cam = $("#cam")[0];
  let stream = null, socket = null, videoData = null, videoUrl = null;

  function notify(text, type = "danger") {
    $("#alert").attr("class", "alert alert-" + type).text(text);
  }
  function clearNotice() { $("#alert").attr("class", "alert d-none"); }

  function request(options) {
    clearNotice();
    return $.ajax(options).fail(xhr => {
      const detail = xhr.responseJSON && xhr.responseJSON.detail;
      notify(xhr.status === 0 ? "Server not running. Start it with: uvicorn backend:app"
        : typeof detail === "string" ? detail : "The request failed. Check the server window.");
    });
  }
  const upload = (url, data) =>
    request({ url, method: "POST", data, processData: false, contentType: false });

  // Viewfinder corners and a name tag for each face
  function drawFaces(canvas, faces) {
    const ctx = canvas.getContext("2d");
    const line = Math.max(2, canvas.width / 250), font = Math.max(14, canvas.width / 45);
    ctx.lineWidth = line;
    ctx.font = `600 ${font}px system-ui, sans-serif`;
    faces.forEach(({ box: [x, y, w, h], name, distance }) => {
      const colour = name === "Unknown" ? "#e8930c" : "#12a57a";
      const c = Math.min(w, h) / 4;
      ctx.strokeStyle = ctx.fillStyle = colour;
      ctx.beginPath();
      [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]
        .forEach(([px, py, dx, dy]) => {
          ctx.moveTo(px + c * dx, py); ctx.lineTo(px, py); ctx.lineTo(px, py + c * dy);
        });
      ctx.stroke();
      const label = distance === null ? name : `${name} (${distance.toFixed(2)})`;
      const top = Math.max(0, y - font * 1.5);
      ctx.fillRect(x, top, ctx.measureText(label).width + 12, font * 1.5);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x + 6, top + font * 1.1);
    });
  }
  function overlay(canvas, width, height, faces) {
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width; canvas.height = height;
    }
    canvas.getContext("2d").clearRect(0, 0, width, height);
    drawFaces(canvas, faces);
  }

  // Image
  $("#imageFile").on("change", function () {
    const file = this.files[0];
    if (!file) return;
    const data = new FormData();
    data.append("file", file);
    $("#imageInfo").text("Recognising");
    upload("/image", data).done(result => {
      const img = new Image();
      img.onload = () => {
        const canvas = $("#imageCanvas")[0];
        canvas.width = result.width; canvas.height = result.height;
        canvas.getContext("2d").drawImage(img, 0, 0, result.width, result.height);
        drawFaces(canvas, result.faces);
        URL.revokeObjectURL(img.src);
      };
      img.onerror = () => notify("This browser cannot display that image. Use JPG or PNG.");
      img.src = URL.createObjectURL(file);
      $("#imageInfo").text(`${result.faces.length} face(s) in ${result.latency_ms} ms`);
      if (!result.faces.length) notify("No face found. Try a clearer, front-facing photo.", "warning");
    }).fail(() => $("#imageInfo").text("Choose a photo to try again."));
  });

  // Video
  $("#videoFile").on("change", function () {
    const file = this.files[0];
    if (!file) return;
    videoData = null;
    URL.revokeObjectURL(videoUrl);
    $(player).removeAttr("src");
    overlay($("#videoCanvas")[0], 0, 0, []);
    const data = new FormData();
    data.append("file", file);
    $("#videoInfo").text("Processing the video. Long videos take a while.");
    $(this).prop("disabled", true);
    upload("/video?skip=" + $("#videoSkip").val(), data).done(result => {
      videoData = result;
      videoUrl = URL.createObjectURL(file);
      player.src = videoUrl;
      player.play().catch(() => {});
      $("#videoInfo").text(`Processed at ${result.processing_fps} FPS`);
      if (!result.frames.some(f => f.length)) notify("No face found in this video.", "warning");
    }).fail(() => $("#videoInfo").text("Choose a video to try again."))
      .always(() => $(this).prop("disabled", false));
  });
  player.onerror = () => {
    if (player.getAttribute("src")) notify("This browser cannot play that format. Use an MP4 (H.264) video.");
  };
  (function paint() {
    if (videoData && player.readyState >= 2) {
      const i = Math.min(Math.floor(player.currentTime * videoData.fps), videoData.frames.length - 1);
      overlay($("#videoCanvas")[0], videoData.width, videoData.height, videoData.frames[i]);
    }
    requestAnimationFrame(paint);
  })();

  // Webcam: send one frame, wait for the answer, send the next
  function stopCamera() {
    if (socket) { socket.onclose = null; socket.close(); socket = null; }
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    cam.srcObject = null;
    $(cam).removeClass("live");
    overlay($("#camCanvas")[0], 0, 0, []);
    $("#start").prop("disabled", false); $("#stop").prop("disabled", true);
    $("#camInfo").text("The camera is off.");
  }
  async function startCamera() {
    clearNotice();
    $("#start").prop("disabled", true);
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    } catch (e) {
      $("#start").prop("disabled", false);
      return notify(e.name === "NotAllowedError"
        ? "Camera blocked. Allow camera access from the address bar, then start again."
        : "Camera unavailable. Check that it is connected and not used by another app.");
    }
    cam.srcObject = stream;
    $(cam).addClass("live");
    $("#stop").prop("disabled", false);
    await cam.play();

    const grab = document.createElement("canvas");
    let last = performance.now(), fps = 0;
    const ws = new WebSocket(`ws://${location.host}/webcam?skip=${$("#camSkip").val()}`);
    socket = ws;
    const send = () => {
      if (ws !== socket || ws.readyState !== WebSocket.OPEN) return;
      grab.width = cam.videoWidth; grab.height = cam.videoHeight;
      grab.getContext("2d").drawImage(cam, 0, 0);
      grab.toBlob(blob => { if (ws.readyState === WebSocket.OPEN) ws.send(blob); }, "image/jpeg", 0.8);
    };
    ws.onopen = send;
    ws.onmessage = event => {
      if (ws !== socket) return;
      const result = JSON.parse(event.data);
      if (result.error) notify(result.error);
      else {
        const now = performance.now();
        fps = 0.9 * fps + 0.1 * (1000 / (now - last));
        last = now;
        overlay($("#camCanvas")[0], grab.width, grab.height, result.faces);
        $("#camInfo").text(`${fps.toFixed(1)} FPS, ${result.latency_ms} ms per processed frame, ` +
          (result.faces.length ? `${result.faces.length} face(s)` : "no face found"));
      }
      requestAnimationFrame(send);
    };
    ws.onclose = () => { stopCamera(); notify("Connection lost. Check that the server is running."); };
  }
  $("#start").on("click", startCamera);
  $("#stop").on("click", stopCamera);
  $("#camSkip").on("change", () => { if (stream) { stopCamera(); startCamera(); } });
  $("button[data-bs-toggle=pill]").on("show.bs.tab", () => { stopCamera(); player.pause(); clearNotice(); });

  // Enrolment and gallery
  function loadGallery() {
    $.getJSON("/gallery").done(({ people }) => {
      const list = $("#gallery").empty();
      if (!people.length) list.append($("<li class='list-group-item'>").text("No one is enrolled yet. Enrol a person to get started."));
      people.forEach(name => {
        const remove = $("<button class='btn btn-sm btn-outline-danger'>Remove</button>").on("click", () =>
          request({ url: "/gallery/" + encodeURIComponent(name), method: "DELETE" }).done(loadGallery));
        list.append($("<li class='list-group-item d-flex justify-content-between align-items-center'>")
          .append($("<span>").text(name), remove));
      });
    });
  }
  $("#enrol").on("click", function () {
    const name = $("#name").val().trim(), files = $("#photos")[0].files;
    if (!name || !files.length) return notify("Enter a name and choose at least one photo.", "warning");
    const data = new FormData();
    data.append("name", name);
    Array.from(files).forEach(f => data.append("files", f));
    $(this).prop("disabled", true);
    upload("/enrol", data).done(r => {
      notify(`Enrolled ${r.name} using ${r.photos_used} of ${files.length} photos.`, "success");
      $("#name, #photos").val("");
      loadGallery();
    }).always(() => $(this).prop("disabled", false));
  });

  function checkServer() {
    $.ajax({ url: "/health", timeout: 4000 })
      .done(() => $("#server").text("Server running").addClass("ok"))
      .fail(() => $("#server").text("Server not running").removeClass("ok"));
  }
  checkServer();
  setInterval(checkServer, 5000);
  loadGallery();
});
