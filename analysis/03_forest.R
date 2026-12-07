pdf(NULL)
suppressMessages({library(forestploter); library(grid)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], check.names = FALSE)

rows <- lapply(unique(d$group), function(g) {
  s <- d[d$group == g, ]
  rbind(data.frame(Analysis = g, Patients = "", Deaths = "", hr = NA, lo = NA, hi = NA, ci = "", head = TRUE),
        data.frame(Analysis = paste0("   ", s$label, "   "), Patients = as.character(s$n), Deaths = as.character(s$deaths),
                   hr = s$hr, lo = s$lo, hi = s$hi, ci = s$hr_ci, head = FALSE))
})
dt <- do.call(rbind, rows)
dt$` ` <- strrep(" ", 40)
names(dt)[names(dt) == "ci"] <- "HR (95% CI)"

style <- forest_theme(base_size = 9, base_family = "sans", ci_pch = 15, ci_col = "#222222", ci_lwd = 1.3,
  refline_gp = gpar(lty = "dashed", col = "#888888"), xaxis_gp = gpar(fontsize = 8),
  core = list(bg_params = list(fill = "white")), colhead = list(fg_params = list(hjust = 0, x = 0.02)))
p <- forest(dt[, c("Analysis", "Patients", "Deaths", " ", "HR (95% CI)")], est = dt$hr, lower = dt$lo,
            upper = dt$hi, ci_column = 4, ref_line = 1, sizes = 0.5, style = style)
p <- set_xaxis(p, xlim = c(0.65, 3.5), ticks_at = c(0.75, 1, 1.5, 2, 3), x_trans = "log")
p <- set_labs(p, xlab = "HR per doubling of LDH")
p <- edit_plot(p, row = which(dt$head), col = 1, gp = gpar(fontface = "bold"))
p <- edit_plot(p, row = which(grepl("primary", dt$Analysis)), col = c(1, 2, 3, 5), gp = gpar(fontface = "bold"))
p <- add_border(p, part = "header", where = "bottom")
ggplot2::ggsave(args[2], p, width = 7.2, height = 0.9 + 0.207 * nrow(dt), dpi = 300, bg = "white")
