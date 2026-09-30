// Standalone X11 viewer for nnsd MNIST inference / test output CSVs.
//
// Usage:  mnist_viewer <csv_file>
//
// Supported CSV formats (produced by nnsd RUN and TEST commands):
//   net*_run_out.csv  — PredictedClass, Input0..Input783
//   net*_test_out.csv — PredictedClass, ExpectedClass, Input0..Input783
//
// Pixel values are 0.0 (background) .. 1.0 (ink), rendered inverted so
// the display shows black ink on white paper.
//
// Keyboard:  ←/→ or n/p or PgDn/PgUp — navigate pages
//            Home / End               — first / last page
//            q or Escape              — quit

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

struct MnistRow {
    int   predicted = -1;
    int   expected  = -1;   // -1 = not present
    float pixels[784]{};
};

static std::vector<std::string> splitCSV(const std::string& line) {
    std::vector<std::string> out;
    std::istringstream ss(line);
    std::string f;
    while (std::getline(ss, f, ',')) out.push_back(f);
    return out;
}

static std::vector<MnistRow> loadCSV(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("Cannot open: " + path);

    std::string hdr;
    std::getline(f, hdr);
    auto cols = splitCSV(hdr);

    int predCol = -1, expCol = -1, firstIn = -1;
    for (int i = 0; i < (int)cols.size(); ++i) {
        if      (cols[i] == "PredictedClass") predCol = i;
        else if (cols[i] == "ExpectedClass")  expCol  = i;
        else if (cols[i] == "Input0")         firstIn = i;
    }
    if (predCol < 0 || firstIn < 0)
        throw std::runtime_error(
            "Missing PredictedClass / Input0 columns in:\n  " + path);

    std::vector<MnistRow> rows;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto fields = splitCSV(line);
        if ((int)fields.size() < firstIn + 784) continue;
        MnistRow r;
        r.predicted = std::stoi(fields[predCol]);
        if (expCol >= 0) r.expected = std::stoi(fields[expCol]);
        for (int i = 0; i < 784; ++i)
            r.pixels[i] = std::stof(fields[firstIn + i]);
        rows.push_back(r);
    }
    return rows;
}

// ---------------------------------------------------------------------------
// Layout constants
// ---------------------------------------------------------------------------

static constexpr int SCALE      = 8;           // display px per MNIST pixel
static constexpr int IMG_PX     = 28 * SCALE;  // 224
static constexpr int GRID_COLS  = 3;
static constexpr int GRID_ROWS  = 2;
static constexpr int PER_PAGE   = GRID_COLS * GRID_ROWS;

static constexpr int H_GAP      = 36;   // gap between image columns
static constexpr int V_GAP      = 22;   // gap between image rows
static constexpr int MARGIN     = 22;   // left / right margin
static constexpr int HEADER_H   = 54;   // header area height
static constexpr int LABEL_H    = 22;   // label row above each image
static constexpr int FOOTER_H   = 30;   // footer area height

static constexpr int WIN_W =
    MARGIN * 2 + GRID_COLS * IMG_PX + (GRID_COLS - 1) * H_GAP;
// = 44 + 672 + 72 = 788

static constexpr int WIN_H =
    HEADER_H + GRID_ROWS * (LABEL_H + IMG_PX) + (GRID_ROWS - 1) * V_GAP + FOOTER_H;
// = 54 + 2*246 + 22 + 30 = 598

// ---------------------------------------------------------------------------
// X11 state
// ---------------------------------------------------------------------------

static Display*    dpy       = nullptr;
static int         scr;
static Window      win;
static Pixmap      buf;          // double-buffer pixmap
static GC          gc;
static XFontStruct *fn_small = nullptr, *fn_large = nullptr;
static Atom        wm_delete;

// Pre-allocated colours
static unsigned long px_bg, px_black, px_header_bg;
static unsigned long px_green, px_red, px_neutral;
static unsigned long px_gray[256];   // MNIST grayscale palette (0=white paper)

static unsigned long allocRGB(int r, int g, int b) {
    XColor c{};
    c.red   = (unsigned short)(r * 257);
    c.green = (unsigned short)(g * 257);
    c.blue  = (unsigned short)(b * 257);
    c.flags = DoRed | DoGreen | DoBlue;
    XAllocColor(dpy, DefaultColormap(dpy, scr), &c);
    return c.pixel;
}

static void initColors() {
    px_bg        = allocRGB(245, 245, 245);
    px_black     = allocRGB(20,  20,  20 );
    px_header_bg = allocRGB(50,  50,  80 );   // dark blue-grey header bar
    px_green     = allocRGB(0,   150, 0  );
    px_red       = allocRGB(200, 0,   0  );
    px_neutral   = allocRGB(60,  60,  60 );

    // MNIST pixel palette: 0.0 = background → white paper; 1.0 = ink → black
    for (int i = 0; i < 256; ++i) {
        int v = 255 - i;   // invert: high pixel value → dark display
        px_gray[i] = allocRGB(v, v, v);
    }
}

static XFontStruct* loadFont(std::initializer_list<const char*> names) {
    for (const char* n : names) {
        XFontStruct* f = XLoadQueryFont(dpy, n);
        if (f) return f;
    }
    return XLoadQueryFont(dpy, "fixed");
}

// ---------------------------------------------------------------------------
// Drawing helpers
// ---------------------------------------------------------------------------

static void drawText(Drawable d, XFontStruct* font, unsigned long color,
                     int x, int y, const char* text) {
    XSetForeground(dpy, gc, color);
    XSetFont(dpy, gc, font->fid);
    XDrawString(dpy, d, gc, x, y, text, (int)strlen(text));
}

static void fillRect(Drawable d, unsigned long color,
                     int x, int y, int w, int h) {
    XSetForeground(dpy, gc, color);
    XFillRectangle(dpy, d, gc, x, y, w, h);
}

// Render one 28×28 MNIST image into the pixmap at pixel position (x0, y0).
static void drawImage(int x0, int y0, const float* pixels) {
    for (int r = 0; r < 28; ++r) {
        for (int c = 0; c < 28; ++c) {
            float v   = pixels[r * 28 + c];
            int   idx = std::max(0, std::min(255, (int)(v * 255.0f + 0.5f)));
            XSetForeground(dpy, gc, px_gray[idx]);
            XFillRectangle(dpy, buf, gc,
                           x0 + c * SCALE, y0 + r * SCALE,
                           SCALE, SCALE);
        }
    }
    // Draw a thin border around the image
    XSetForeground(dpy, gc, allocRGB(180, 180, 180));
    XDrawRectangle(dpy, buf, gc, x0 - 1, y0 - 1, IMG_PX + 1, IMG_PX + 1);
}

// ---------------------------------------------------------------------------
// Page rendering
// ---------------------------------------------------------------------------

static void renderPage(const std::vector<MnistRow>& rows,
                       int page, int totalPages, const std::string& fname) {
    bool hasExp = !rows.empty() && rows[0].expected >= 0;
    int  start  = page * PER_PAGE;

    // ---- background ----
    fillRect(buf, px_bg, 0, 0, WIN_W, WIN_H);

    // ---- header bar ----
    fillRect(buf, px_header_bg, 0, 0, WIN_W, HEADER_H - 6);

    char hdr[512];
    snprintf(hdr, sizeof(hdr), "  MNIST Viewer  |  %s", fname.c_str());
    drawText(buf, fn_large, allocRGB(255, 255, 200), 0, 20, hdr);

    snprintf(hdr, sizeof(hdr),
             "  Page %d / %d   |   showing %d - %d of %d   |"
             "   \xe2\x86\x90 \xe2\x86\x92  n p  PgDn PgUp  Home End   |   Q = quit",
             page + 1, totalPages,
             start + 1,
             std::min(start + PER_PAGE, (int)rows.size()),
             (int)rows.size());
    drawText(buf, fn_small, allocRGB(200, 220, 255), 0, 40, hdr);

    // ---- image grid ----
    for (int slot = 0; slot < PER_PAGE; ++slot) {
        int idx = start + slot;
        if (idx >= (int)rows.size()) break;

        int gr = slot / GRID_COLS;
        int gc_ = slot % GRID_COLS;

        int img_x = MARGIN + gc_ * (IMG_PX + H_GAP);
        int img_y = HEADER_H + gr * (LABEL_H + IMG_PX + V_GAP) + LABEL_H;

        const MnistRow& row = rows[idx];

        // ---- label ----
        char label[128];
        int label_y = img_y - 6;   // baseline just above image

        if (hasExp) {
            bool ok = (row.predicted == row.expected);
            if (ok) {
                snprintf(label, sizeof(label),
                         "#%d   Pred: %d   Exp: %d   \xe2\x9c\x93 OK",
                         idx + 1, row.predicted, row.expected);
                drawText(buf, fn_small, px_green, img_x, label_y, label);
            } else {
                snprintf(label, sizeof(label),
                         "#%d   Pred: %d   Exp: %d   \xe2\x9c\x97 WRONG",
                         idx + 1, row.predicted, row.expected);
                // Highlight wrong label background
                int tw = XTextWidth(fn_small, label, (int)strlen(label));
                fillRect(buf, allocRGB(255, 230, 230),
                         img_x - 2, label_y - fn_small->ascent - 2,
                         tw + 4, fn_small->ascent + fn_small->descent + 4);
                drawText(buf, fn_small, px_red, img_x, label_y, label);
            }
        } else {
            snprintf(label, sizeof(label),
                     "#%d   Predicted:  %d", idx + 1, row.predicted);
            drawText(buf, fn_small, px_neutral, img_x, label_y, label);
        }

        // ---- image pixels ----
        drawImage(img_x, img_y, row.pixels);
    }

    // ---- footer ----
    int foot_y = WIN_H - FOOTER_H + fn_small->ascent + 4;
    XSetForeground(dpy, gc, allocRGB(180, 180, 180));
    XDrawLine(dpy, buf, gc, 0, WIN_H - FOOTER_H, WIN_W, WIN_H - FOOTER_H);
    snprintf(hdr, sizeof(hdr),
             "  %d images total  |  Page %d / %d  |  %.0f%% accuracy",
             (int)rows.size(), page + 1, totalPages,
             [&]() -> double {
                 if (!hasExp) return 0.0;
                 int correct = 0;
                 for (auto& r : rows)
                     if (r.predicted == r.expected) ++correct;
                 return 100.0 * correct / (double)rows.size();
             }());
    if (!hasExp) {
        // Don't show accuracy when no ground truth
        snprintf(hdr, sizeof(hdr),
                 "  %d images total  |  Page %d / %d",
                 (int)rows.size(), page + 1, totalPages);
    }
    drawText(buf, fn_small, px_neutral, 0, foot_y, hdr);

    // ---- blit to window ----
    XCopyArea(dpy, buf, win, gc, 0, 0, WIN_W, WIN_H, 0, 0);
    XFlush(dpy);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <csv_file>\n\n"
                "  csv_file: net*_run_out.csv  or  net*_test_out.csv\n"
                "  (produced by the nnsd RUN / TEST commands)\n",
                argv[0]);
        return 1;
    }

    // --- load data ---
    std::vector<MnistRow> rows;
    try {
        rows = loadCSV(argv[1]);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    if (rows.empty()) {
        fprintf(stderr, "Error: no data rows in %s\n", argv[1]);
        return 1;
    }

    std::string fpath = argv[1];
    std::string fname = fpath;
    auto slash = fname.rfind('/');
    if (slash != std::string::npos) fname = fname.substr(slash + 1);

    int totalPages = ((int)rows.size() + PER_PAGE - 1) / PER_PAGE;
    int page       = 0;

    // --- X11 setup ---
    dpy = XOpenDisplay(nullptr);
    if (!dpy) {
        fprintf(stderr, "Cannot open X display. Is DISPLAY set?\n");
        return 1;
    }
    scr = DefaultScreen(dpy);

    initColors();

    fn_small = loadFont({
        "-misc-fixed-medium-r-normal--15-140-75-75-c-90-iso8859-1",
        "9x15",
        "fixed"
    });
    fn_large = loadFont({
        "-misc-fixed-bold-r-normal--15-140-75-75-c-90-iso8859-1",
        "-misc-fixed-bold-r-normal--13-120-75-75-c-80-iso8859-1",
        "9x15bold",
        "fixed"
    });

    win = XCreateSimpleWindow(
        dpy, RootWindow(dpy, scr),
        100, 100, WIN_W, WIN_H, 0,
        px_black, px_bg);

    buf = XCreatePixmap(dpy, win, WIN_W, WIN_H,
                        DefaultDepth(dpy, scr));

    gc = XCreateGC(dpy, win, 0, nullptr);

    // Window title & class
    char title[256];
    snprintf(title, sizeof(title), "MNIST Viewer — %s", fname.c_str());
    XStoreName(dpy, win, title);
    XSetIconName(dpy, win, "MNIST Viewer");

    // WM_DELETE_WINDOW so close button works
    wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);

    // Fixed window size (no resize)
    XSizeHints hints{};
    hints.flags      = PMinSize | PMaxSize;
    hints.min_width  = hints.max_width  = WIN_W;
    hints.min_height = hints.max_height = WIN_H;
    XSetWMNormalHints(dpy, win, &hints);

    XSelectInput(dpy, win, ExposureMask | KeyPressMask | StructureNotifyMask);
    XMapWindow(dpy, win);

    // --- event loop ---
    renderPage(rows, page, totalPages, fname);

    while (true) {
        XEvent ev;
        XNextEvent(dpy, &ev);

        if (ev.type == ClientMessage &&
            (Atom)ev.xclient.data.l[0] == wm_delete)
            break;

        if (ev.type == Expose && ev.xexpose.count == 0)
            XCopyArea(dpy, buf, win, gc, 0, 0, WIN_W, WIN_H, 0, 0);

        if (ev.type == KeyPress) {
            KeySym ks = XLookupKeysym(&ev.xkey, 0);
            int prev  = page;

            if (ks == XK_q || ks == XK_Q || ks == XK_Escape)
                break;
            else if ((ks == XK_Right || ks == XK_n || ks == XK_Next)
                     && page < totalPages - 1)  ++page;
            else if ((ks == XK_Left  || ks == XK_p || ks == XK_Prior)
                     && page > 0)               --page;
            else if (ks == XK_Home)   page = 0;
            else if (ks == XK_End)    page = totalPages - 1;

            if (page != prev)
                renderPage(rows, page, totalPages, fname);
        }
    }

    // --- cleanup ---
    XFreePixmap(dpy, buf);
    XFreeGC(dpy, gc);
    if (fn_small) XFreeFont(dpy, fn_small);
    if (fn_large) XFreeFont(dpy, fn_large);
    XCloseDisplay(dpy);
    return 0;
}
