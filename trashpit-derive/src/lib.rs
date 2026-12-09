//! Proc-macro derive implementation for `trashpit::Trace`.

#![warn(missing_docs)]

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use std::collections::HashSet;
use syn::{
    Attribute, Data, DeriveInput, Error, Fields, GenericArgument, Ident, Index, LitStr,
    Path, PathArguments, Result, ReturnType, Token, Type, WherePredicate,
    parse::ParseStream, parse_macro_input, parse_quote, punctuated::Punctuated,
    spanned::Spanned,
};

/// Derive `trashpit::Trace` for a struct or enum.
///
/// Generates `const MAY_CYCLE`, `is_acyclic`, and `trace` from all non-ignored
/// fields, failing to compile if any non-ignored field does not implement
/// `Trace`.
///
/// # Container attributes
///
/// - `#[trace(cyclic)]`: sets `const MAY_CYCLE: bool = true` without inspecting
///   field `MAY_CYCLE` constants. Needed to break `const`-evaluation cycles
///   (`E0391`) on mutually recursive types or recursion hidden behind a type
///   alias. Direct self-recursion is detected automatically.
/// - `#[trace(acyclic)]`: sets `const MAY_CYCLE: bool = false` (while still
///   checking that all non-ignored fields implement `Trace`). Useful for
///   recursive types known to contain no cooperative locks.
/// - `#[trace(bound = "K: trashpit::Trace, V: trashpit::Trace")]`: replaces the
///   auto-generated `Trace` bounds on generic type parameters with the given
///   comma-separated `where` predicates (pass `""` for no extra bounds).
/// - `#[trace(crate = path::to::trashpit)]`: overrides the `::trashpit` crate
///   path used in generated code.
///
/// # Field and variant attributes
///
/// - `#[trace(ignore)]`: excludes a field (or all fields of an enum variant)
///   from `MAY_CYCLE`, `is_acyclic`, `trace`, and automatic generic bounds.
///   Safe even if misused (an ignored `Gc` field can at worst prevent cycle
///   reclamation, never cause UB).
#[proc_macro_derive(Trace, attributes(trace))]
pub fn derive_trace(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand_trace(&input).unwrap_or_else(Error::into_compile_error).into()
}

struct ContainerAttrs {
    crate_path: Option<Path>,
    cyclic: Option<Span>,
    acyclic: Option<Span>,
    bounds: Option<Vec<WherePredicate>>,
}

impl ContainerAttrs {
    fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out =
            Self { crate_path: None, cyclic: None, acyclic: None, bounds: None };
        for attr in attrs {
            if !attr.path().is_ident("trace") {
                continue;
            }
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("cyclic") {
                    if !meta.input.is_empty() && !meta.input.peek(Token![,]) {
                        return Err(meta.error("`cyclic` does not take a value"));
                    }
                    if out.cyclic.replace(meta.path.span()).is_some() {
                        return Err(meta.error("duplicate `cyclic` attribute"));
                    }
                    Ok(())
                } else if meta.path.is_ident("acyclic") {
                    if !meta.input.is_empty() && !meta.input.peek(Token![,]) {
                        return Err(meta.error("`acyclic` does not take a value"));
                    }
                    if out.acyclic.replace(meta.path.span()).is_some() {
                        return Err(meta.error("duplicate `acyclic` attribute"));
                    }
                    Ok(())
                } else if meta.path.is_ident("crate") {
                    if out.crate_path.is_some() {
                        return Err(meta.error("duplicate `crate` attribute"));
                    }
                    let value = meta.value()?;
                    let path = parse_path_or_str(value)?;
                    out.crate_path = Some(path);
                    Ok(())
                } else if meta.path.is_ident("bound") {
                    let value = meta.value()?;
                    let lit: LitStr = value.parse()?;
                    let parsed = lit.parse_with(
                        Punctuated::<WherePredicate, Token![,]>::parse_terminated,
                    )?;
                    out.bounds.get_or_insert_with(Vec::new).extend(parsed);
                    Ok(())
                } else {
                    Err(meta.error(
                        "unknown `#[trace(...)]` container attribute; \
                         expected `cyclic`, `acyclic`, `bound = \"...\"`, or `crate = ...`",
                    ))
                }
            })?;
        }
        if let (Some(_), Some(acyclic_span)) = (out.cyclic, out.acyclic) {
            return Err(Error::new(
                acyclic_span,
                "cannot specify both `cyclic` and `acyclic`",
            ));
        }
        Ok(out)
    }
}

fn parse_path_or_str(input: ParseStream<'_>) -> Result<Path> {
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        lit.parse()
    } else {
        input.parse()
    }
}

fn parse_ignore_attr(attrs: &[Attribute]) -> Result<bool> {
    let mut ignored = false;
    for attr in attrs {
        if !attr.path().is_ident("trace") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("ignore") {
                if !meta.input.is_empty() && !meta.input.peek(Token![,]) {
                    return Err(meta.error("`ignore` does not take a value"));
                }
                if ignored {
                    return Err(meta.error("duplicate `ignore` attribute"));
                }
                ignored = true;
                Ok(())
            } else {
                Err(meta.error(
                    "unknown `#[trace(...)]` field/variant attribute; expected `ignore`",
                ))
            }
        })?;
    }
    Ok(ignored)
}

fn is_phantom_data(path: &Path) -> bool {
    path.segments.last().is_some_and(|seg| seg.ident == "PhantomData")
}

fn is_self_path(path: &Path, self_ident: &Ident) -> bool {
    if path.leading_colon.is_some() {
        return false;
    }
    match path.segments.len() {
        1 => {
            let id = &path.segments[0].ident;
            id == "Self" || id == self_ident
        }
        2 => path.segments[0].ident == "self" && path.segments[1].ident == *self_ident,
        _ => false,
    }
}

fn scan_type(
    ty: &Type,
    self_ident: &Ident,
    type_params: &HashSet<Ident>,
    mentions_self: &mut bool,
    used_params: &mut HashSet<Ident>,
) {
    match ty {
        Type::Path(tp) => {
            if let Some(qself) = &tp.qself {
                scan_type(&qself.ty, self_ident, type_params, mentions_self, used_params);
            } else {
                if is_self_path(&tp.path, self_ident) {
                    *mentions_self = true;
                }
                if tp.path.leading_colon.is_none() && tp.path.segments.len() == 1 {
                    let id = &tp.path.segments[0].ident;
                    if type_params.contains(id) {
                        used_params.insert(id.clone());
                    }
                }
                if is_phantom_data(&tp.path) {
                    return;
                }
            }
            for seg in &tp.path.segments {
                match &seg.arguments {
                    PathArguments::None => {}
                    PathArguments::AngleBracketed(ab) => {
                        for arg in &ab.args {
                            match arg {
                                GenericArgument::Type(inner) => scan_type(
                                    inner,
                                    self_ident,
                                    type_params,
                                    mentions_self,
                                    used_params,
                                ),
                                GenericArgument::AssocType(assoc) => scan_type(
                                    &assoc.ty,
                                    self_ident,
                                    type_params,
                                    mentions_self,
                                    used_params,
                                ),
                                _ => {}
                            }
                        }
                    }
                    PathArguments::Parenthesized(paren) => {
                        for input in &paren.inputs {
                            scan_type(
                                input,
                                self_ident,
                                type_params,
                                mentions_self,
                                used_params,
                            );
                        }
                        if let ReturnType::Type(_, out) = &paren.output {
                            scan_type(
                                out,
                                self_ident,
                                type_params,
                                mentions_self,
                                used_params,
                            );
                        }
                    }
                }
            }
        }
        Type::Array(a) => {
            scan_type(&a.elem, self_ident, type_params, mentions_self, used_params);
        }
        Type::Slice(s) => {
            scan_type(&s.elem, self_ident, type_params, mentions_self, used_params);
        }
        Type::Tuple(t) => {
            for elem in &t.elems {
                scan_type(elem, self_ident, type_params, mentions_self, used_params);
            }
        }
        Type::Reference(r) => {
            scan_type(&r.elem, self_ident, type_params, mentions_self, used_params);
        }
        Type::Ptr(p) => {
            scan_type(&p.elem, self_ident, type_params, mentions_self, used_params);
        }
        Type::Paren(p) => {
            scan_type(&p.elem, self_ident, type_params, mentions_self, used_params);
        }
        Type::Group(g) => {
            scan_type(&g.elem, self_ident, type_params, mentions_self, used_params);
        }
        _ => {}
    }
}

fn expand_trace(input: &DeriveInput) -> Result<TokenStream2> {
    let attrs = ContainerAttrs::parse(&input.attrs)?;
    let krate: Path = attrs.crate_path.unwrap_or_else(|| parse_quote!(::trashpit));
    let name = &input.ident;
    let type_params: HashSet<Ident> =
        input.generics.type_params().map(|p| p.ident.clone()).collect();

    let mut traced_tys: Vec<&Type> = Vec::new();
    let mut mentions_self = false;
    let mut used_params: HashSet<Ident> = HashSet::new();

    let (is_acyclic_body, trace_body, uses_visitor) = match &input.data {
        Data::Union(u) => {
            return Err(Error::new_spanned(
                u.union_token,
                "#[derive(Trace)] is not supported on unions",
            ));
        }
        Data::Struct(ds) => {
            let mut acyclic_checks = Vec::new();
            let mut trace_calls = Vec::new();
            for (idx, field) in ds.fields.iter().enumerate() {
                if parse_ignore_attr(&field.attrs)? {
                    continue;
                }
                let ty = &field.ty;
                traced_tys.push(ty);
                scan_type(ty, name, &type_params, &mut mentions_self, &mut used_params);
                let access = match &field.ident {
                    Some(id) => quote!(&self.#id),
                    None => {
                        let i = Index::from(idx);
                        quote!(&self.#i)
                    }
                };
                acyclic_checks.push(quote!(<#ty as #krate::Trace>::is_acyclic(#access)));
                trace_calls.push(
                    quote!(<#ty as #krate::Trace>::trace(#access, __trashpit_visitor)),
                );
            }
            let acyclic = if acyclic_checks.is_empty() {
                quote!(true)
            } else {
                quote!(#(#acyclic_checks)&&*)
            };
            let (trace, uses_v) = join_trace_calls(&trace_calls);
            (acyclic, trace, uses_v)
        }
        Data::Enum(de) => {
            let mut acyclic_arms = Vec::new();
            let mut trace_arms = Vec::new();
            let mut any_traced = false;

            for variant in &de.variants {
                let vident = &variant.ident;
                let variant_ignored = parse_ignore_attr(&variant.attrs)?;
                let mut field_ignored = Vec::with_capacity(variant.fields.len());
                for field in &variant.fields {
                    field_ignored.push(parse_ignore_attr(&field.attrs)?);
                }

                let mut bindings = Vec::new();
                let mut acyclic_checks = Vec::new();
                let mut trace_calls = Vec::new();
                let mut has_ignored = false;

                for (idx, (field, f_ign)) in
                    variant.fields.iter().zip(field_ignored).enumerate()
                {
                    if variant_ignored || f_ign {
                        has_ignored = true;
                        if matches!(variant.fields, Fields::Unnamed(_)) {
                            bindings.push(quote!(_));
                        }
                        continue;
                    }
                    any_traced = true;
                    let ty = &field.ty;
                    traced_tys.push(ty);
                    scan_type(
                        ty,
                        name,
                        &type_params,
                        &mut mentions_self,
                        &mut used_params,
                    );
                    let bind = format_ident!("__field_{idx}");
                    match &field.ident {
                        Some(fid) => bindings.push(quote!(#fid: #bind)),
                        None => bindings.push(quote!(#bind)),
                    }
                    acyclic_checks
                        .push(quote!(<#ty as #krate::Trace>::is_acyclic(#bind)));
                    trace_calls.push(
                        quote!(<#ty as #krate::Trace>::trace(#bind, __trashpit_visitor)),
                    );
                }

                let pat = match &variant.fields {
                    Fields::Unit => quote!(Self::#vident),
                    Fields::Unnamed(_) => {
                        if trace_calls.is_empty() {
                            quote!(Self::#vident(..))
                        } else {
                            quote!(Self::#vident(#(#bindings),*))
                        }
                    }
                    Fields::Named(_) => {
                        if trace_calls.is_empty() {
                            quote!(Self::#vident { .. })
                        } else if has_ignored {
                            quote!(Self::#vident { #(#bindings,)* .. })
                        } else {
                            quote!(Self::#vident { #(#bindings),* })
                        }
                    }
                };

                let arm_acyclic = if acyclic_checks.is_empty() {
                    quote!(true)
                } else {
                    quote!(#(#acyclic_checks)&&*)
                };
                let (arm_trace, _) = join_trace_calls(&trace_calls);
                acyclic_arms.push(quote!(#pat => #arm_acyclic,));
                trace_arms.push(quote!(#pat => { #arm_trace }));
            }

            if !any_traced {
                (quote!(true), quote!(::core::result::Result::Ok(())), false)
            } else {
                (
                    quote!(match self { #(#acyclic_arms)* }),
                    quote!(match self { #(#trace_arms)* }),
                    true,
                )
            }
        }
    };

    let may_cycle_expr = if attrs.acyclic.is_some() {
        quote!(false)
    } else if attrs.cyclic.is_some() || mentions_self {
        quote!(true)
    } else if traced_tys.is_empty() {
        quote!(false)
    } else {
        quote!(#(<#traced_tys as #krate::Trace>::MAY_CYCLE)||*)
    };

    let mut generics = input.generics.clone();
    {
        let where_clause = generics.make_where_clause();
        if let Some(custom_bounds) = attrs.bounds {
            where_clause.predicates.extend(custom_bounds);
        } else {
            for tp in input.generics.type_params() {
                if used_params.contains(&tp.ident) {
                    let id = &tp.ident;
                    where_clause.predicates.push(parse_quote!(#id: #krate::Trace));
                }
            }
        }
    }
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

    let visitor_pat =
        if uses_visitor { quote!(__trashpit_visitor) } else { quote!(_visitor) };

    let is_acyclic_fn = if traced_tys.is_empty() {
        quote! {
            #[inline(always)]
            fn is_acyclic(&self) -> bool {
                true
            }
        }
    } else {
        quote! {
            #[inline]
            fn is_acyclic(&self) -> bool {
                if !Self::MAY_CYCLE {
                    return true;
                }
                #is_acyclic_body
            }
        }
    };

    let trace_fn = if !uses_visitor {
        quote! {
            #[inline(always)]
            fn trace(&self, #visitor_pat: &mut #krate::Visitor<'_>) -> #krate::TraceResult {
                ::core::result::Result::Ok(())
            }
        }
    } else {
        quote! {
            #[inline]
            fn trace(&self, #visitor_pat: &mut #krate::Visitor<'_>) -> #krate::TraceResult {
                if !Self::MAY_CYCLE {
                    return ::core::result::Result::Ok(());
                }
                #trace_body
            }
        }
    };

    Ok(quote! {
        #[automatically_derived]
        unsafe impl #impl_generics #krate::Trace for #name #ty_generics #where_clause {
            const MAY_CYCLE: bool = #may_cycle_expr;

            #is_acyclic_fn

            #trace_fn
        }
    })
}

fn join_trace_calls(calls: &[TokenStream2]) -> (TokenStream2, bool) {
    match calls.split_last() {
        None => (quote!(::core::result::Result::Ok(())), false),
        Some((last, init)) => (quote!(#(#init?;)* #last), true),
    }
}
