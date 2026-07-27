// lot_pole_lineshape_Flatte_fullscan.C
// ROOT6 macro comparing Flatte d sigma / dM sensitivity to
//   (1) the coupling ratio R = g_KK^2 / g_etapi^2 at the central PDG pole
//   (2) the pole position at the central coupling ratio
//
// For every chosen pole and R, solve M_bare and g_etapi^2 from
//   D_II(s_pole) = 0,
// while keeping all couplings positive and M_bare real.
//
// Run:
//   root -l -q lot_pole_lineshape_Flatte_fullscan.C
//
// Output (when saveOutput=true):
//   Flatte_PDG_two_comparisons.pdf/png
//
// Observable:
//   d sigma / dM ~ 2 M g_etapi^2 rho_etapi(M) / |D(M^2)|^2
// up to a common slowly varying production factor.

#include <TCanvas.h>
#include <TGraph.h>
#include <TH2D.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TStyle.h>
#include <TString.h>
#include <TPad.h>
#include <TColor.h>
#include <TAxis.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace FlatteFullScan {

using cd = std::complex<double>;

// ------------------------- physics constants -------------------------
constexpr double kMpi  = 0.13957039; // GeV
constexpr double kMeta = 0.547862;   // GeV
constexpr double kKch  = 0.493677;   // GeV
constexpr double kK0   = 0.497611;   // GeV
constexpr double kMK   = 0.5 * (kKch + kK0);
constexpr double kKKThreshold = 2.0 * kMK;

// Mass range for line shapes
constexpr double kMMin = 0.90; // GeV
constexpr double kMMax = 1.08; // GeV
constexpr int    kNMass = 1801;

// Coupling ratios shown as curves
  //const std::vector<double> kCurveRatios = {0.40, 0.70, 1.05, 1.50, 2.00};
const std::vector<double> kCurveRatios = {0.40, 1.05, 2.00};

constexpr double kCentralPoleRe = 995.0;  // MeV
constexpr double kCentralPoleIm = -27.5;  // MeV
constexpr double kCentralRatio  = 1.05;

// Representative pole positions for gallery [MeV]
struct PoleMeV {
  double re;
  double im;
  const char* label;
};

const std::vector<PoleMeV> kGalleryPoles = {
  {980.0,  -20.0, "below threshold, narrow"},
  {980.0,  -35.0, "below threshold, broad"},
  {995.0,  -27.5, "central PDG region"},
  {1010.0, -20.0, "above threshold, narrow"},
  {1010.0, -35.0, "above threshold, broad"}
};

// Pole grid for heatmaps
constexpr double kPoleReMin = 970.0;  // MeV
constexpr double kPoleReMax = 1030.0; // MeV
constexpr int    kNPoleRe   = 61;

constexpr double kRatioMin = 0.35;
constexpr double kRatioMax = 2.05;
constexpr int    kNRatio   = 69;

const std::vector<double> kMapPoleIm = {-20.0, -27.5, -35.0}; // MeV

// Bugg central values
constexpr double kBuggPoleRe = 989.0; // MeV
constexpr double kBuggPoleIm = -40.0; // MeV
constexpr double kBuggRatio  = 1.05;

struct Parameters {
  double poleReMeV = 0.0;
  double poleImMeV = 0.0;
  double ratio = 0.0;
  double mBare = 0.0;   // GeV
  double gEtaSq = 0.0;  // GeV^2
  double gKKSq = 0.0;   // GeV^2
  bool valid = false;
};

struct ShapeMetrics {
  double peakMassMeV = std::numeric_limits<double>::quiet_NaN();
  double fwhmMeV = std::numeric_limits<double>::quiet_NaN();
  double asymmetry = std::numeric_limits<double>::quiet_NaN();
  double maximum = 0.0;
  bool valid = false;
};

cd Rho(const cd& s, double m1, double m2)
{
  const double sp = (m1 + m2) * (m1 + m2);
  const double sm = (m1 - m2) * (m1 - m2);
  return std::sqrt((cd(1.0, 0.0) - sp / s) *
                   (cd(1.0, 0.0) - sm / s));
}

double RhoPhysical(double m, double m1, double m2)
{
  if (m <= m1 + m2) return 0.0;
  const double s = m * m;
  const double sp = (m1 + m2) * (m1 + m2);
  const double sm = (m1 - m2) * (m1 - m2);
  const double x = (1.0 - sp / s) * (1.0 - sm / s);
  return x > 0.0 ? std::sqrt(x) : 0.0;
}

// Sheet convention used in the corrected fixed-pole macro:
// principal sqrt at Im(s_pole)<0 is retained for eta-pi,
// while the KK branch is reversed for the dominant sheet-II pole.
Parameters SolveAtFixedPole(double poleReMeV, double poleImMeV, double ratio)
{
  Parameters p;
  p.poleReMeV = poleReMeV;
  p.poleImMeV = poleImMeV;
  p.ratio = ratio;

  const cd ePole(poleReMeV / 1000.0, poleImMeV / 1000.0);
  const cd sPole = ePole * ePole;

  const cd rhoEtaII = +Rho(sPole, kMeta, kMpi);
  const cd rhoKKII  = -Rho(sPole, kMK, kMK);
  const cd c = cd(0.0, 1.0) * (rhoEtaII + ratio * rhoKKII);

  if (std::abs(c.imag()) < 1.0e-14) return p;

  p.gEtaSq = -sPole.imag() / c.imag();
  p.gKKSq  = ratio * p.gEtaSq;

  const cd m2 = sPole + p.gEtaSq * c;

  if (!(p.gEtaSq > 0.0) || !(p.gKKSq > 0.0) || !(m2.real() > 0.0)) return p;
  if (std::abs(m2.imag()) > 1.0e-7) return p;

  p.mBare = std::sqrt(m2.real());

  // Reject strongly pathological solutions from the displayed scan.
  // This still leaves a broad physically illustrative range.
  if (p.mBare < 0.70 || p.mBare > 1.30 || p.gEtaSq > 2.0 || p.gKKSq > 3.0) return p;

  p.valid = true;
  return p;
}

cd DenominatorPhysical(double m, const Parameters& p)
{
  const cd s(m * m, 1.0e-12);
  const cd rhoEta = Rho(s, kMeta, kMpi);
  const cd rhoKK  = Rho(s, kMK, kMK);

  return cd(p.mBare * p.mBare, 0.0) - s
       - cd(0.0, 1.0) * (p.gEtaSq * rhoEta + p.gKKSq * rhoKK);
}

double DSigmaDm(double m, const Parameters& p)
{
  if (!p.valid) return 0.0;
  const cd d = DenominatorPhysical(m, p);
  const double rhoEta = RhoPhysical(m, kMeta, kMpi);
  const double den = std::norm(d);
  if (!(den > 0.0)) return 0.0;
  return 2.0 * m * p.gEtaSq * rhoEta / den;
}

std::vector<double> MakeMassGrid()
{
  std::vector<double> m(kNMass);
  for (int i = 0; i < kNMass; ++i)
    m[i] = kMMin + (kMMax - kMMin) * i / (kNMass - 1.0);
  return m;
}

std::vector<double> MakeShape(const Parameters& p, const std::vector<double>& masses)
{
  std::vector<double> y(masses.size(), 0.0);
  for (std::size_t i = 0; i < masses.size(); ++i) y[i] = DSigmaDm(masses[i], p);
  return y;
}

double InterpolateCrossing(double x1, double y1, double x2, double y2, double target)
{
  if (std::abs(y2 - y1) < 1.0e-15) return 0.5 * (x1 + x2);
  return x1 + (target - y1) * (x2 - x1) / (y2 - y1);
}

double IntegrateWindow(const std::vector<double>& m,
                       const std::vector<double>& y,
                       double lo, double hi)
{
  double integral = 0.0;
  for (std::size_t i = 1; i < m.size(); ++i) {
    const double xa = m[i - 1];
    const double xb = m[i];
    if (xb <= lo || xa >= hi) continue;

    const double x1 = std::max(xa, lo);
    const double x2 = std::min(xb, hi);
    if (x2 <= x1) continue;

    const double slope = (y[i] - y[i - 1]) / (xb - xa);
    const double y1 = y[i - 1] + slope * (x1 - xa);
    const double y2 = y[i - 1] + slope * (x2 - xa);
    integral += 0.5 * (y1 + y2) * (x2 - x1);
  }
  return integral;
}

ShapeMetrics ComputeMetrics(const Parameters& p,
                            const std::vector<double>& masses)
{
  ShapeMetrics out;
  if (!p.valid) return out;

  const std::vector<double> y = MakeShape(p, masses);
  const auto itMax = std::max_element(y.begin(), y.end());
  if (itMax == y.end() || !(*itMax > 0.0)) return out;

  const int iMax = static_cast<int>(std::distance(y.begin(), itMax));
  out.maximum = *itMax;
  out.peakMassMeV = 1000.0 * masses[iMax];

  const double half = 0.5 * out.maximum;
  double left = std::numeric_limits<double>::quiet_NaN();
  double right = std::numeric_limits<double>::quiet_NaN();

  for (int i = iMax; i > 0; --i) {
    if (y[i - 1] <= half && y[i] >= half) {
      left = InterpolateCrossing(masses[i - 1], y[i - 1], masses[i], y[i], half);
      break;
    }
  }
  for (int i = iMax; i < static_cast<int>(y.size()) - 1; ++i) {
    if (y[i] >= half && y[i + 1] <= half) {
      right = InterpolateCrossing(masses[i], y[i], masses[i + 1], y[i + 1], half);
      break;
    }
  }

  if (std::isfinite(left) && std::isfinite(right) && right > left)
    out.fwhmMeV = 1000.0 * (right - left);

  const double delta = 0.020; // 20 MeV around KK threshold
  const double below = IntegrateWindow(masses, y, kKKThreshold - delta, kKKThreshold);
  const double above = IntegrateWindow(masses, y, kKKThreshold, kKKThreshold + delta);
  if (below > 0.0) out.asymmetry = above / below;

  out.valid = std::isfinite(out.peakMassMeV);
  return out;
}

int CurveColor(std::size_t i)
{
  const int colors[] = {kBlue + 1, kAzure + 7, kBlack, kMagenta + 1, kRed + 1};
  return colors[i % 5];
}

int CurveStyle(std::size_t i)
{
  const int styles[] = {1, 2, 1, 7, 9};
  return styles[i % 5];
}

void StyleGraph(TGraph* g, std::size_t i)
{
  g->SetLineColor(CurveColor(i));
  g->SetLineStyle(CurveStyle(i));
  g->SetLineWidth(std::abs(kCurveRatios[i] - 1.05) < 1.0e-8 ? 4 : 3);
}

void DrawThresholdLine(double ymax, bool label = true)
{
  const double x = 1000.0 * kKKThreshold;
  auto* line = new TLine(x, 0.0, x, ymax);
  line->SetLineStyle(2);
  line->SetLineColor(kGray + 2);
  line->SetLineWidth(2);
  line->Draw("same");

  if (label) {
    auto* text = new TLatex(x + 2.0, 0.035 * ymax, "K#bar{K} threshold");
    text->SetTextColor(kGray + 2);
    text->SetTextSize(0.026);
    text->Draw();
  }
}

void ConfigureStyle()
{
  gStyle->SetOptStat(0);
  gStyle->SetTitleBorderSize(0);
  gStyle->SetPadLeftMargin(0.13);
  gStyle->SetPadBottomMargin(0.13);
  gStyle->SetPadRightMargin(0.05);
  gStyle->SetPadTopMargin(0.10);
  gStyle->SetTitleSize(0.050, "XY");
  gStyle->SetLabelSize(0.040, "XY");
  gStyle->SetNumberContours(100);
}

struct ComparisonCase {
  double poleReMeV;
  double poleImMeV;
  double ratio;
  int color;
  const char* label;
};

TGraph* MakeNormalizedGraph(const ComparisonCase& curve,
                            const std::vector<double>& masses,
                            const char* name)
{
  const Parameters p = SolveAtFixedPole(curve.poleReMeV,
                                        curve.poleImMeV,
                                        curve.ratio);
  const std::vector<double> y = MakeShape(p, masses);
  const double ymax = y.empty() ? 0.0 : *std::max_element(y.begin(), y.end());

  auto* graph = new TGraph(kNMass);
  graph->SetName(name);
  for (int i = 0; i < kNMass; ++i)
    graph->SetPoint(i, 1000.0 * masses[i], ymax > 0.0 ? y[i] / ymax : 0.0);
  graph->SetLineColor(curve.color);
  graph->SetLineWidth(curve.color == kBlack ? 4 : 3);
  return graph;
}

void DrawComparisonPanel(const std::vector<ComparisonCase>& curves,
                         const char* title,
                         const char* graphPrefix)
{
  const std::vector<double> masses = MakeMassGrid();
  constexpr double ymax = 1.12;

  auto* frame = gPad->DrawFrame(1000.0 * kMMin, 0.0,
                                1000.0 * kMMax, ymax,
                                ";Mass [MeV];normalized d#sigma/dM");
  frame->SetTitle(title);

  std::vector<TGraph*> graphs;
  for (std::size_t i = 0; i < curves.size(); ++i) {
    graphs.push_back(MakeNormalizedGraph(
      curves[i], masses, Form("%s_%zu", graphPrefix, i)));
    graphs.back()->Draw("L same");
  }
  DrawThresholdLine(ymax, true);

  auto* legend = new TLegend(0.56, 0.70, 0.93, 0.88);
  legend->SetBorderSize(0);
  legend->SetFillStyle(0);
  legend->SetTextSize(0.027);
  for (std::size_t i = 0; i < curves.size(); ++i)
    legend->AddEntry(graphs[i], curves[i].label, "l");
  legend->Draw();
}

void DrawPDGComparisons(bool saveOutput)
{
  // In both panels: lower-side variation = blue, center = black,
  // upper-side variation = red.
  const std::vector<ComparisonCase> couplingCases = {
    {kCentralPoleRe, kCentralPoleIm, 0.40, kBlue + 1,
     "g_{K#bar{K}}^{2}/g_{#eta#pi}^{2} = 0.40"},
    {kCentralPoleRe, kCentralPoleIm, kCentralRatio, kBlack,
     "g_{K#bar{K}}^{2}/g_{#eta#pi}^{2} = 1.05"},
    {kCentralPoleRe, kCentralPoleIm, 2.00, kRed + 1,
     "g_{K#bar{K}}^{2}/g_{#eta#pi}^{2} = 2.00"}
  };
  const std::vector<ComparisonCase> poleCases = {
    {980.0, -20.0, kCentralRatio, kBlue + 1,
     "#sqrt{s_{pole}} = 980 - 20i MeV"},
    {kCentralPoleRe, kCentralPoleIm, kCentralRatio, kBlack,
     "#sqrt{s_{pole}} = 995 - 27.5i MeV"},
    {1010.0, -35.0, kCentralRatio, kRed + 1,
     "#sqrt{s_{pole}} = 1010 - 35i MeV"}
  };

  auto* canvas = new TCanvas("cFlattePDGComparisons",
                             "Flatte PDG comparisons", 1500, 650);
  canvas->Divide(2, 1, 0.003, 0.003);

  canvas->cd(1);
  DrawComparisonPanel(couplingCases,
                      "Central PDG pole: coupling variation",
                      "gCouplingComparison");

  canvas->cd(2);
  DrawComparisonPanel(poleCases,
                      "Central coupling: pole-position variation",
                      "gPoleComparison");

  canvas->Update();
  if (saveOutput) {
    canvas->SaveAs("Flatte_PDG_two_comparisons.pdf");
    canvas->SaveAs("Flatte_PDG_two_comparisons.png");
  }
}

void DrawGallery(bool saveOutput)
{
  const std::vector<double> masses = MakeMassGrid();

  auto* c = new TCanvas("cFlatteGallery", "Flatte line-shape gallery", 1500, 950);
  c->Divide(3, 2, 0.002, 0.002);

  TLegend* sharedLegend = nullptr;

  for (std::size_t ip = 0; ip < kGalleryPoles.size(); ++ip) {
    c->cd(static_cast<int>(ip) + 1);
    gPad->SetGrid(0, 0);

    std::vector<TGraph*> graphs;
    double ymax = 1.08;

    for (std::size_t ir = 0; ir < kCurveRatios.size(); ++ir) {
      const Parameters p = SolveAtFixedPole(kGalleryPoles[ip].re,
                                            kGalleryPoles[ip].im,
                                            kCurveRatios[ir]);
      const std::vector<double> y = MakeShape(p, masses);
      const double maxY = y.empty() ? 0.0 : *std::max_element(y.begin(), y.end());

      auto* g = new TGraph(kNMass);
      g->SetName(Form("gGallery_p%zu_r%zu", ip, ir));
      for (int i = 0; i < kNMass; ++i) {
        const double yn = maxY > 0.0 ? y[i] / maxY : 0.0;
        g->SetPoint(i, 1000.0 * masses[i], yn);
      }
      StyleGraph(g, ir);
      graphs.push_back(g);
    }

    auto* frame = gPad->DrawFrame(1000.0 * kMMin, 0.0,
                                  1000.0 * kMMax, ymax,
                                  ";M_{#eta#pi} [MeV];(d#sigma/dM)/(d#sigma/dM)_{max}");
    frame->SetTitle(Form("#sqrt{s_{pole}} = %.0f %+.1fi MeV",
                         kGalleryPoles[ip].re, kGalleryPoles[ip].im));
    for (auto* g : graphs) g->Draw("L same");
    DrawThresholdLine(ymax, ip == 0);

    auto* desc = new TLatex();
    desc->SetNDC();
    desc->SetTextSize(0.030);
    desc->DrawLatex(0.16, 0.84, kGalleryPoles[ip].label);

    if (ip == 0) {
      sharedLegend = new TLegend(0.16, 0.49, 0.60, 0.80);
      sharedLegend->SetBorderSize(0);
      sharedLegend->SetFillStyle(0);
      sharedLegend->SetTextSize(0.030);
      for (std::size_t ir = 0; ir < kCurveRatios.size(); ++ir)
        sharedLegend->AddEntry(graphs[ir],
          Form("g_{K#bar{K}}^{2}/g_{#eta#pi}^{2} = %.2f", kCurveRatios[ir]), "l");
      sharedLegend->Draw();
    }
  }

  // Sixth panel: pole locations used in the gallery.
  c->cd(6);
  auto* framePole = gPad->DrawFrame(970.0, -40.0, 1020.0, -15.0,
                                    ";Re #sqrt{s_{pole}} [MeV];Im #sqrt{s_{pole}} [MeV]");
  framePole->SetTitle("Representative pole positions");

  auto* thrPole = new TLine(1000.0 * kKKThreshold, -40.0,
                            1000.0 * kKKThreshold, -15.0);
  thrPole->SetLineStyle(2);
  thrPole->SetLineColor(kGray + 2);
  thrPole->SetLineWidth(2);
  thrPole->Draw("same");

  auto* gp = new TGraph(static_cast<int>(kGalleryPoles.size()));
  for (std::size_t i = 0; i < kGalleryPoles.size(); ++i)
    gp->SetPoint(static_cast<int>(i), kGalleryPoles[i].re, kGalleryPoles[i].im);
  gp->SetMarkerStyle(20);
  gp->SetMarkerSize(1.5);
  gp->SetMarkerColor(kBlack);
  gp->Draw("P same");

  for (std::size_t i = 0; i < kGalleryPoles.size(); ++i) {
    auto* t = new TLatex(kGalleryPoles[i].re + 1.0,
                         kGalleryPoles[i].im + (i % 2 == 0 ? 0.8 : -1.4),
                         Form("P%zu", i + 1));
    t->SetTextSize(0.032);
    t->Draw();
  }

  c->Update();
  if (saveOutput) {
    //c->SaveAs("Flatte_gallery.pdf");
    //c->SaveAs("Flatte_gallery.png");
  }
}

TH2D* MakeMetricMap(const char* name,
                    const char* title,
                    double poleImMeV,
                    int metricIndex,
                    const std::vector<double>& masses)
{
  auto* h = new TH2D(name, title,
                     kNPoleRe, kPoleReMin - 0.5, kPoleReMax + 0.5,
                     kNRatio, kRatioMin, kRatioMax);
  h->SetDirectory(nullptr);

  for (int ix = 1; ix <= kNPoleRe; ++ix) {
    const double poleRe = kPoleReMin + (kPoleReMax - kPoleReMin) * (ix - 1.0) / (kNPoleRe - 1.0);
    for (int iy = 1; iy <= kNRatio; ++iy) {
      const double ratio = kRatioMin + (kRatioMax - kRatioMin) * (iy - 1.0) / (kNRatio - 1.0);
      const Parameters p = SolveAtFixedPole(poleRe, poleImMeV, ratio);
      const ShapeMetrics m = ComputeMetrics(p, masses);

      double value = 0.0;
      if (m.valid) {
        if (metricIndex == 0) value = m.peakMassMeV;
        if (metricIndex == 1 && std::isfinite(m.fwhmMeV)) value = m.fwhmMeV;
        if (metricIndex == 2 && std::isfinite(m.asymmetry)) value = m.asymmetry;
      }
      h->SetBinContent(ix, iy, value);
    }
  }
  return h;
}

void DrawMaps(bool saveOutput)
{
  const std::vector<double> masses = MakeMassGrid();

  auto* c = new TCanvas("cFlatteMaps", "Flatte sensitivity maps", 1550, 1250);
  c->Divide(3, 3, 0.004, 0.004);

  const char* metricTitles[] = {
    "Peak position M_{peak} [MeV]",
    "FWHM [MeV]",
    "A_{asym} = I_{above}/I_{below}"
  };

  int pad = 1;
  for (std::size_t ii = 0; ii < kMapPoleIm.size(); ++ii) {
    for (int metric = 0; metric < 3; ++metric, ++pad) {
      c->cd(pad);
      gPad->SetRightMargin(0.16);

      auto* h = MakeMetricMap(Form("hMetric_%zu_%d", ii, metric),
                              Form("-Im #sqrt{s_{pole}} = %.1f MeV: %s",
                                   -kMapPoleIm[ii], metricTitles[metric]),
                              kMapPoleIm[ii], metric, masses);

      h->GetXaxis()->SetTitle("Re #sqrt{s_{pole}} [MeV]");
      h->GetYaxis()->SetTitle("g_{K#bar{K}}^{2}/g_{#eta#pi}^{2}");
      h->GetZaxis()->SetTitle(metricTitles[metric]);

      // Useful common ranges for visual comparison across rows.
      if (metric == 0) { h->SetMinimum(970.0); h->SetMaximum(1015.0); }
      if (metric == 1) { h->SetMinimum(20.0);  h->SetMaximum(150.0); }
      if (metric == 2) { h->SetMinimum(0.25);  h->SetMaximum(1.60); }

      h->Draw("COLZ");

      auto* threshold = new TLine(1000.0 * kKKThreshold, kRatioMin,
                                  1000.0 * kKKThreshold, kRatioMax);
      threshold->SetLineStyle(2);
      threshold->SetLineColor(kWhite);
      threshold->SetLineWidth(2);
      threshold->Draw("same");

      auto* centralR = new TLine(kPoleReMin, 1.05, kPoleReMax, 1.05);
      centralR->SetLineStyle(3);
      centralR->SetLineColor(kBlack);
      centralR->SetLineWidth(2);
      centralR->Draw("same");
    }
  }

  c->Update();
  if (saveOutput) {
    c->SaveAs("Flatte_sensitivity_maps.pdf");
    c->SaveAs("Flatte_sensitivity_maps.png");
  }
}

void DrawBuggCentral(bool saveOutput)
{
  const std::vector<double> masses = MakeMassGrid();
  const Parameters p = SolveAtFixedPole(kBuggPoleRe, kBuggPoleIm, kBuggRatio);
  const std::vector<double> y = MakeShape(p, masses);
  const double ymax = y.empty() ? 1.0 : *std::max_element(y.begin(), y.end());
  const ShapeMetrics metrics = ComputeMetrics(p, masses);

  auto* c = new TCanvas("cBuggCentral", "Bugg central absolute d sigma/dM", 900, 720);
  auto* frame = gPad->DrawFrame(1000.0 * kMMin, 0.0,
                                1000.0 * kMMax, 1.15 * ymax,
                                ";M_{#eta#pi} [MeV];d#sigma/dM_{#eta#pi} [arb.]");
  frame->SetTitle("Bugg central pole: absolute d#sigma/dM");

  auto* g = new TGraph(kNMass);
  for (int i = 0; i < kNMass; ++i) g->SetPoint(i, 1000.0 * masses[i], y[i]);
  g->SetLineColor(kBlack);
  g->SetLineWidth(4);
  g->Draw("L same");
  DrawThresholdLine(1.15 * ymax, true);

  auto* info = new TLatex();
  info->SetNDC();
  info->SetTextSize(0.034);
  info->DrawLatex(0.16, 0.88, Form("#sqrt{s_{pole}} = %.0f %+.0fi MeV", kBuggPoleRe, kBuggPoleIm));
  info->DrawLatex(0.16, 0.83, Form("g_{K#bar{K}}^{2}/g_{#eta#pi}^{2} = %.2f", kBuggRatio));
  if (p.valid) {
    info->DrawLatex(0.16, 0.78, Form("M_{bare} = %.1f MeV", 1000.0 * p.mBare));
    info->DrawLatex(0.16, 0.73, Form("g_{#eta#pi}^{2} = %.4f GeV^{2}", p.gEtaSq));
    info->DrawLatex(0.16, 0.68, Form("g_{K#bar{K}}^{2} = %.4f GeV^{2}", p.gKKSq));
  }
  if (metrics.valid) {
    info->DrawLatex(0.60, 0.88, Form("M_{peak} = %.1f MeV", metrics.peakMassMeV));
    if (std::isfinite(metrics.fwhmMeV))
      info->DrawLatex(0.60, 0.83, Form("FWHM = %.1f MeV", metrics.fwhmMeV));
    if (std::isfinite(metrics.asymmetry))
      info->DrawLatex(0.60, 0.78, Form("A_{asym} = %.3f", metrics.asymmetry));
  }

  c->Update();
  if (saveOutput) {
    c->SaveAs("Flatte_Bugg_central_absolute.pdf");
    c->SaveAs("Flatte_Bugg_central_absolute.png");
  }

  std::cout << "\nBugg central fixed-pole solution\n"
            << "--------------------------------\n"
            << "pole = " << kBuggPoleRe << " " << kBuggPoleIm << " i MeV\n"
            << "R = " << kBuggRatio << "\n"
            << "valid = " << p.valid << "\n";
  if (p.valid) {
    std::cout << "M_bare = " << 1000.0 * p.mBare << " MeV\n"
              << "g_eta^2 = " << p.gEtaSq << " GeV^2\n"
              << "g_KK^2 = " << p.gKKSq << " GeV^2\n";
  }
}

} // namespace FlatteFullScan

void a0_flatte(bool saveOutput = false)
{
  using namespace FlatteFullScan;
  ConfigureStyle();

  DrawPDGComparisons(saveOutput);


}
