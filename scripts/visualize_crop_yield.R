# visualize_crop_yield.R
# Creates a set of ggplot2 visualizations from the Kaggle/FAO-style crop yield CSV
# Usage:
#   Rscript scripts/visualize_crop_yield.R [--input path/to/crop_yield.csv] [--outdir plots] [--year 2019] [--crop Rice]
#
# The script will prefer `data/processed/kaggle_production.csv` if it exists, otherwise will fall back
# to the raw `crop_yield.csv` in the project root. It writes PNG files to the output directory.

suppressPackageStartupMessages({
  library(optparse)
  library(readr)
  library(dplyr)
  library(ggplot2)
  library(stringr)
  library(tidyr)
  library(viridis)
})

option_list <- list(
  make_option(c("-i", "--input"), type="character", default=NULL,
              help="Input CSV path. If omitted, script looks for data/processed/kaggle_production.csv then crop_yield.csv.",
              metavar="file"),
  make_option(c("-o", "--outdir"), type="character", default="plots",
              help="Output directory for PNGs", metavar="dir"),
  make_option(c("-y", "--year"), type="integer", default=2005,
              help="Year to focus some plots on (if available)"),
  make_option(c("-c", "--crop"), type="character", default="Rice",
              help="Crop name to plot time series for (default: Rice)")
)
opt <- parse_args(OptionParser(option_list = option_list))

inp <- opt$input
outdir <- opt$outdir
plot_year <- opt$year
focus_crop <- opt$crop

if (!dir.exists(outdir)) dir.create(outdir, recursive = TRUE)

# choose input
cand1 <- file.path("data", "processed", "kaggle_production.csv")
cand2 <- file.path("crop_yield.csv")
if (!is.null(inp) && file.exists(inp)) {
  csv_path <- inp
} else if (file.exists(cand1)) {
  csv_path <- cand1
} else if (file.exists(cand2)) {
  csv_path <- cand2
} else {
  stop("No input CSV found. Place your data at data/processed/kaggle_production.csv or crop_yield.csv or pass --input")
}

message("Reading: ", csv_path)
# read permissively
raw <- read_csv(csv_path, show_col_types = FALSE)

# Normalize column names
names(raw) <- str_trim(names(raw))
col_lower <- tolower(names(raw))

# Heuristics to detect columns
has_state <- any(col_lower %in% c('state', 'states'))
has_district <- any(col_lower %in% c('district', 'districts'))
has_crop <- any(col_lower %in% c('crop','crops'))
has_area <- any(col_lower %in% c('area','area_ha','area (ha)','area (ha)'))
has_production <- any(col_lower %in% c('production','annual_production','production (t)'))
has_yield <- any(col_lower %in% c('yield','yield_per_ha','yield (kg/ha)','yieldperha'))
has_year <- any(col_lower %in% c('year','crop_year','crop_years','crop_year'))

# Build a working dataframe with columns: state/district, crop, year (if available), area_ha, production, yield_per_ha
df <- raw

# Map common names
map_col <- function(poss) {
  for (p in poss) {
    idx <- which(col_lower == tolower(p))
    if (length(idx)) return(names(df)[idx[1]])
  }
  return(NULL)
}

col_state <- map_col(c('State','state'))
col_district <- map_col(c('District','district'))
col_crop <- map_col(c('Crop','crop'))
col_year <- map_col(c('Crop_Year','Year','year'))
col_area <- map_col(c('Area','area','Area (ha)','area_ha'))
col_prod <- map_col(c('Production','production','Annual_Production','annual_production'))
col_yield <- map_col(c('Yield','yield','Yield_per_ha','yield_per_ha'))

# If district missing, fall back to state
if (is.null(col_district) && !is.null(col_state)) {
  df$district <- df[[col_state]]
  col_district <- 'district'
}

# Create canonical columns where possible
if (!is.null(col_crop)) df$crop <- df[[col_crop]]
if (!is.null(col_year)) df$year <- df[[col_year]]
if (!is.null(col_area)) df$area_ha <- as.numeric(df[[col_area]])
if (!is.null(col_prod)) df$production <- as.numeric(df[[col_prod]])
if (!is.null(col_yield)) df$yield_per_ha <- as.numeric(df[[col_yield]])

# If production missing but area & yield present
if (is.null(col_prod) && !is.null(col_area) && !is.null(col_yield)) {
  df$production <- df$area_ha * df$yield_per_ha
}
# If yield missing but production & area present
if (is.null(col_yield) && !is.null(col_area) && !is.null(col_prod)) {
  df$yield_per_ha <- df$production / df$area_ha
}

# Ensure crop and district/state columns exist
if (is.null(col_crop) && is.null(df$crop)) stop('Could not find a crop column')
if (is.null(col_district) && is.null(df$district) && is.null(df$state)) stop('Could not find district or state column')

# Prefer 'district' if exists else 'state' column
if (!is.null(col_district)) {
  df$place <- df[[col_district]]
} else if (!is.null(col_state)) {
  df$place <- df[[col_state]]
} else if (!is.null(df$district)) {
  df$place <- df$district
}

# Prepare tidy dataframe for plotting
plot_df <- df %>%
  mutate(crop = as.character(crop), place = as.character(place)) %>%
  select(any_of(c('crop','place','year','area_ha','production','yield_per_ha')))

# Convert year to numeric if present
if ('year' %in% names(plot_df)) {
  plot_df$year <- as.integer(plot_df$year)
} else {
  # create a placeholder year column so downstream grouping code can run
  plot_df$year <- NA_integer_
}

# 1) Time series: production over years for a focus crop across the country (aggregated by year)
if ('year' %in% names(plot_df) && 'production' %in% names(plot_df)) {
  ts_df <- plot_df %>% filter(tolower(crop) == tolower(focus_crop)) %>%
    group_by(year) %>% summarise(total_prod = sum(production, na.rm = TRUE)) %>% ungroup()
  if (nrow(ts_df) > 1) {
    p1 <- ggplot(ts_df, aes(x = year, y = total_prod)) +
      geom_line(color='steelblue', size=1) + geom_point() +
      labs(title = paste('Production over time for', focus_crop), y='Total production', x='Year') +
      theme_minimal()
    ggsave(filename = file.path(outdir, paste0('timeseries_', focus_crop, '.png')), plot = p1, width=10, height=5)
  }
}

# We'll now produce a set of ~10 plots with fallbacks so the folder contains a robust visual summary.
# Prepare some aggregated tables used by multiple plots
prod_by_place_year <- plot_df %>% filter(!is.na(production)) %>% group_by(place, year) %>% summarise(total_prod = sum(production, na.rm=TRUE)) %>% ungroup()
prod_by_crop_year <- plot_df %>% filter(!is.na(production)) %>% group_by(crop, year) %>% summarise(total_prod = sum(production, na.rm=TRUE)) %>% ungroup()
prod_by_place_crop <- plot_df %>% filter(!is.na(production)) %>% group_by(place, crop) %>% summarise(total_prod = sum(production, na.rm=TRUE)) %>% ungroup()

# Plot A: Top 10 crops by total production (all years)
top_crops_all <- prod_by_crop_year %>% group_by(crop) %>% summarise(prod=sum(total_prod, na.rm=TRUE)) %>% arrange(desc(prod)) %>% slice_head(n=10)
if (nrow(top_crops_all) > 0) {
  p_a <- ggplot(top_crops_all, aes(x=reorder(crop, prod), y=prod)) + geom_col(fill='darkorange') + coord_flip() +
    labs(title='Top 10 crops by total production (all years)', x='', y='Total production') + theme_minimal()
  ggsave(filename=file.path(outdir,'top10_crops_all.png'), plot=p_a, width=10, height=6)
}

# Plot B: Top 15 places by total production (all years)
top_places_all <- prod_by_place_crop %>% group_by(place) %>% summarise(prod=sum(total_prod, na.rm=TRUE)) %>% arrange(desc(prod)) %>% slice_head(n=15)
if (nrow(top_places_all) > 0) {
  p_b <- ggplot(top_places_all, aes(x=reorder(place, prod), y=prod)) + geom_col(fill='steelblue') + coord_flip() +
    labs(title='Top 15 places by total production (all years)', x='', y='Total production') + theme_minimal()
  ggsave(filename=file.path(outdir,'top15_places_all.png'), plot=p_b, width=10, height=7)
}

# Plot C: Stacked area of top 6 crops over time (if year present)
top6_crops <- top_crops_all %>% slice_head(n=6) %>% pull(crop)
if ('year' %in% names(plot_df) && length(top6_crops)>0) {
  stacked_df <- prod_by_crop_year %>% filter(crop %in% top6_crops)
  p_c <- ggplot(stacked_df, aes(x=year, y=total_prod, fill=crop)) + geom_area(alpha=0.8) +
    labs(title='Stacked area: top 6 crops over time', x='Year', y='Production') + theme_minimal()
  ggsave(filename=file.path(outdir,'stacked_top6_crops.png'), plot=p_c, width=10, height=6)
}

# Plot D: Heatmap of crop vs place (but create fallback that aggregates across years if year not present)
hm_df <- if('year' %in% names(plot_df)) plot_df %>% filter(year==plot_year) %>% group_by(crop, place) %>% summarise(total_prod=sum(production, na.rm=TRUE)) %>% ungroup() else prod_by_place_crop
top_crops_hm <- hm_df %>% group_by(crop) %>% summarise(prod=sum(total_prod, na.rm=TRUE)) %>% arrange(desc(prod)) %>% slice_head(n=15) %>% pull(crop)
top_places_hm <- hm_df %>% group_by(place) %>% summarise(prod=sum(total_prod, na.rm=TRUE)) %>% arrange(desc(prod)) %>% slice_head(n=20) %>% pull(place)
hm_small <- hm_df %>% filter(crop %in% top_crops_hm, place %in% top_places_hm)
if (nrow(hm_small)>0) {
  p_d <- ggplot(hm_small, aes(x=place, y=crop, fill=total_prod)) + geom_tile() + scale_fill_viridis_c() +
    labs(title = paste('Production heatmap (', ifelse('year' %in% names(plot_df), plot_year, 'all years'), ')'), x='', y='') + theme_minimal() + theme(axis.text.x = element_text(angle=45, hjust=1))
  ggsave(filename=file.path(outdir,'heatmap_place_crop.png'), plot=p_d, width=12, height=8)
}

# Plot E: Boxplot of yield by top 8 crops (use mean yield by place to reduce duplicates)
if ('yield_per_ha' %in% names(plot_df)) {
  yield_agg <- plot_df %>% group_by(crop, place) %>% summarise(mean_yield = mean(yield_per_ha, na.rm=TRUE)) %>% ungroup()
  top8_crops <- yield_agg %>% group_by(crop) %>% summarise(prod = mean(mean_yield, na.rm=TRUE)) %>% arrange(desc(prod)) %>% slice_head(n=8) %>% pull(crop)
  ysmall <- yield_agg %>% filter(crop %in% top8_crops)
  if (nrow(ysmall)>0) {
    p_e <- ggplot(ysmall, aes(x=reorder(crop, mean_yield, FUN=median), y=mean_yield)) + geom_boxplot(fill='forestgreen') + coord_flip() +
      labs(title='Yield distribution across places (top 8 crops)', x='', y='Mean yield per ha') + theme_minimal()
    ggsave(filename=file.path(outdir,'yield_boxplot_top8.png'), plot=p_e, width=10, height=6)
  }
}

# Plot F: Scatter of area vs production (random sample to keep it light)
if ('area_ha' %in% names(plot_df) && 'production' %in% names(plot_df)) {
  sp <- plot_df %>% filter(!is.na(area_ha) & !is.na(production)) %>% sample_n(size = min(2000, nrow(.)))
  if (nrow(sp)>10) {
    p_f <- ggplot(sp, aes(x=area_ha, y=production)) + geom_point(alpha=0.4) + scale_x_log10() + scale_y_log10() +
      labs(title='Area vs Production (sample, log-log)', x='Area (ha)', y='Production') + theme_minimal()
    ggsave(filename=file.path(outdir,'area_vs_production_scatter.png'), plot=p_f, width=8, height=6)
  }
}

# Plot G: Correlation heatmap of numeric columns (area, production, yield) aggregated by crop
num_df <- plot_df %>% group_by(crop) %>% summarise(area = mean(as.numeric(area_ha), na.rm=TRUE), prod = mean(as.numeric(production), na.rm=TRUE), yield = mean(as.numeric(yield_per_ha), na.rm=TRUE)) %>% ungroup()
if (nrow(num_df) > 3) {
  cor_mat <- cor(num_df %>% select(where(is.numeric)), use = 'pairwise.complete.obs')
  corm <- as.data.frame(as.table(cor_mat))
  p_g <- ggplot(corm, aes(Var1, Var2, fill=Freq)) + geom_tile() + scale_fill_viridis_c(limits=c(-1,1)) +
    labs(title='Correlation heatmap (area/prod/yield)') + theme_minimal()
  ggsave(filename=file.path(outdir,'correlation_heatmap.png'), plot=p_g, width=6, height=5)
}

# Plot H: Bar chart of production share by crop for the chosen year or overall
if ('production' %in% names(plot_df)) {
  share_df <- if ('year' %in% names(plot_df)) plot_df %>% filter(year==plot_year) %>% group_by(crop) %>% summarise(prod=sum(production, na.rm=TRUE)) %>% arrange(desc(prod)) %>% slice_head(n=12) else prod_by_crop_year %>% group_by(crop) %>% summarise(prod=sum(total_prod, na.rm=TRUE)) %>% arrange(desc(prod)) %>% slice_head(n=12)
  if (nrow(share_df)>0) {
    p_h <- ggplot(share_df, aes(x=reorder(crop, prod), y=prod)) + geom_col(fill='purple') + coord_flip() + labs(title='Top crops production share', x='', y='Production') + theme_minimal()
    ggsave(filename=file.path(outdir,'top_crops_share.png'), plot=p_h, width=10, height=6)
  }
}

# Plot I: Histogram of production per place (log scale) to show skew
if ('production' %in% names(plot_df)) {
  place_prod <- plot_df %>% group_by(place) %>% summarise(prod = sum(as.numeric(production), na.rm=TRUE)) %>% ungroup()
  if (nrow(place_prod)>10) {
    p_i <- ggplot(place_prod, aes(x=prod)) + geom_histogram(bins=40, fill='darkcyan') + scale_x_log10() + labs(title='Distribution of production per place (log scale)', x='Total production', y='Count') + theme_minimal()
    ggsave(filename=file.path(outdir,'production_per_place_hist.png'), plot=p_i, width=8, height=5)
  }
}

# Plot J: Small multiples - production by crop for top 6 crops (faceted bar charts for selected year or overall)
top6 <- top_crops_all %>% slice_head(n=6) %>% pull(crop)
if (length(top6)>0) {
  facet_df <- if ('year' %in% names(plot_df)) plot_df %>% filter(crop %in% top6, year==plot_year) %>% group_by(crop, place) %>% summarise(prod=sum(production, na.rm=TRUE)) %>% ungroup() else plot_df %>% filter(crop %in% top6) %>% group_by(crop, place) %>% summarise(prod=sum(production, na.rm=TRUE)) %>% ungroup()
  facet_small <- facet_df %>% group_by(crop) %>% arrange(desc(prod)) %>% slice_head(n=8) %>% ungroup()
  if (nrow(facet_small)>0) {
    p_j <- ggplot(facet_small, aes(x=reorder(place, prod), y=prod)) + geom_col(fill='steelblue') + coord_flip() + facet_wrap(~crop, scales='free') + labs(title='Top places for top 6 crops') + theme_minimal()
    ggsave(filename=file.path(outdir,'facet_top6_crops_places.png'), plot=p_j, width=14, height=9)
  }
}

# 2) Top N places by production in a given year
if ('production' %in% names(plot_df) && 'year' %in% names(plot_df)) {
  top_df <- plot_df %>% filter(year == plot_year) %>%
    group_by(place) %>% summarise(total_prod = sum(production, na.rm=TRUE)) %>%
    arrange(desc(total_prod)) %>% slice_head(n = 20)
  if (nrow(top_df) > 0) {
    p2 <- ggplot(top_df, aes(x = reorder(place, total_prod), y = total_prod)) +
      geom_col(fill='tomato') + coord_flip() +
      labs(title = paste('Top 20 places by production in', plot_year), x='', y='Total production') +
      theme_minimal()
    ggsave(filename = file.path(outdir, paste0('top_places_', plot_year, '.png')), plot = p2, width=10, height=7)
  }
}

# 3) Heatmap: crop vs place production (wide heatmap for a selected year)
if ('production' %in% names(plot_df) && 'year' %in% names(plot_df)) {
  hm_df <- plot_df %>% filter(year == plot_year) %>%
    group_by(crop, place) %>% summarise(total_prod = sum(production, na.rm=TRUE)) %>% ungroup()
  # keep top 15 crops and top 20 places to keep heatmap readable
  top_crops <- hm_df %>% group_by(crop) %>% summarise(prod=sum(total_prod)) %>% arrange(desc(prod)) %>% slice_head(n=15) %>% pull(crop)
  top_places <- hm_df %>% group_by(place) %>% summarise(prod=sum(total_prod)) %>% arrange(desc(prod)) %>% slice_head(n=20) %>% pull(place)
  hm_small <- hm_df %>% filter(crop %in% top_crops, place %in% top_places)
  if (nrow(hm_small) > 0) {
    p3 <- ggplot(hm_small, aes(x = place, y = crop, fill = total_prod)) +
      geom_tile() + scale_fill_viridis_c(option='plasma') +
      labs(title = paste('Production heatmap (', plot_year, ')'), x='', y='') +
      theme_minimal() + theme(axis.text.x = element_text(angle=45, hjust=1))
    ggsave(filename = file.path(outdir, paste0('heatmap_', plot_year, '.png')), plot = p3, width=12, height=8)
  }
}

# 4) Yield distribution across places for a crop in a year
if ('yield_per_ha' %in% names(plot_df) && 'year' %in% names(plot_df)) {
  yd <- plot_df %>% filter(year == plot_year, tolower(crop) == tolower(focus_crop)) %>%
    group_by(place) %>% summarise(mean_yield = mean(yield_per_ha, na.rm=TRUE)) %>% ungroup()
  if (nrow(yd) > 0) {
    p4 <- ggplot(yd, aes(x = mean_yield)) + geom_histogram(fill='darkgreen', bins=30) +
      labs(title = paste('Distribution of mean yield for', focus_crop, 'in', plot_year), x='Yield per ha', y='Count') + theme_minimal()
    ggsave(filename = file.path(outdir, paste0('yield_dist_', focus_crop, '_', plot_year, '.png')), plot = p4, width=8, height=5)
  }
}

message('Plots written to: ', normalizePath(outdir))

# Summary CSV: aggregated by place & crop over all years (useful for quick checks)
summary_out <- file.path(outdir, 'summary_by_place_crop.csv')
agg_sum <- plot_df %>% group_by(place, crop) %>% summarise(
  area_ha = sum(coalesce(as.numeric(area_ha), 0), na.rm=TRUE),
  annual_production = sum(coalesce(as.numeric(production), 0), na.rm=TRUE),
  mean_yield = mean(as.numeric(yield_per_ha), na.rm=TRUE)
) %>% ungroup()
write_csv(agg_sum, summary_out)

message('Wrote summary CSV: ', summary_out)
